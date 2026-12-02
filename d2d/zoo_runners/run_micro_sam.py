# micro-SAM 2 automatic instance segmentation (SAM 2.1 tiny + cell decoder, hvit_t_cells), run inside its own environment
# (models/segmentation_zoo/envs/micro_sam) by d2d/zoo.py. Never imports d2d.
#   python run_micro_sam.py <in_dir> <out_dir> [model_type]
# Reads every PNG in in_dir, writes out_dir/<stem>.npy (int32 instance labels).
# Weights go to MICROSAM_CACHEDIR, which d2d sets to models/segmentation_zoo/micro_sam.
import sys
from pathlib import Path

import numpy as np
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
model_type = sys.argv[3] if len(sys.argv) > 3 else 'hvit_t_cells'
dst.mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter  # noqa: E402

device = 'cuda' if torch.cuda.is_available() else 'cpu'
predictor, segmenter = get_predictor_and_segmenter(model_type=model_type, device=device)
for p in sorted(src.glob('*.png')):
    img = np.asarray(Image.open(p).convert('L'))
    lab = automatic_instance_segmentation(predictor=predictor, segmenter=segmenter, input_path=img, ndim=2, verbose=False)
    np.save(dst / f'{p.stem}.npy', np.asarray(lab, np.int32))
    print(p.stem, int(np.asarray(lab).max()), flush=True)
