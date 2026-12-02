# HoVer-Net nucleus instance segmentation (TIAToolbox 2.1, PanNuke weights), run inside its own
# environment (models/segmentation_zoo/envs/hovernet) by d2d/zoo.py. Never imports d2d.
#   python run_hovernet.py <in_dir> <out_dir>
# Reads every PNG in in_dir, writes out_dir/<stem>.npy (int32 instance labels).
# Weights go to models/segmentation_zoo/tiatoolbox (TIATOOLBOX_HOME, set below: TIAToolbox reads
# its home from rcParam, not from the environment).
#
# HoVer-Net fast takes 256 px patches and predicts the central 164 px, so each image is padded
# by 46 px and cut into patches every 164 px; a nucleus on a tile border can come out in two pieces.
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

import tiatoolbox  # noqa: E402
tiatoolbox.rcParam['TIATOOLBOX_HOME'] = Path(os.environ.get('TIATOOLBOX_HOME', Path(__file__).resolve().parents[2]
                                                            / 'models' / 'segmentation_zoo' / 'tiatoolbox'))
import torch  # noqa: E402
from skimage.draw import polygon  # noqa: E402
from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor  # noqa: E402

IN, OUT = 256, 164
M = (IN - OUT) // 2
eng = NucleusInstanceSegmentor(model='hovernet_fast-pannuke', batch_size=4,
                               device='cuda' if torch.cuda.is_available() else 'cpu', verbose=False)
for p in sorted(src.glob('*.png')):
    img = np.asarray(Image.open(p).convert('RGB'))
    h, w = img.shape[:2]
    ny, nx = math.ceil(h / OUT), math.ceil(w / OUT)
    pad = np.pad(img, ((M, ny * OUT - h + M), (M, nx * OUT - w + M), (0, 0)), mode='reflect')
    origins = [(y * OUT, x * OUT) for y in range(ny) for x in range(nx)]
    patches = np.stack([pad[y:y + IN, x:x + IN] for y, x in origins])
    out = eng.run(patches, patch_mode=True, output_type='dict')
    lab = np.zeros((h, w), np.int32)
    n = 0
    for (y0, x0), contours in zip(origins, out['contours']):
        for c in contours:
            c = np.asarray(c)
            if c.ndim == 2:
                c = c[(c >= 0).all(1)]          # ragged contours are padded with INT_MIN rows
            if c.ndim != 2 or len(c) < 3:
                continue
            n += 1
            rr, cc = polygon(c[:, 1] + y0, c[:, 0] + x0, (h, w))
            lab[rr, cc] = n
    np.save(dst / f'{p.stem}.npy', lab)
    print(p.stem, n, flush=True)
