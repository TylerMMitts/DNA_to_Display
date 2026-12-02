# Omnipose instance segmentation, run inside its own environment
# (models/segmentation_zoo/envs/omnipose) by d2d/zoo.py. Never imports d2d.
#   python run_omnipose.py <in_dir> <out_dir> [model_type]
# Reads every PNG in in_dir, writes out_dir/<stem>.npy (int32 instance labels).
# Weights go to CELLPOSE_LOCAL_MODELS_PATH (models/segmentation_zoo/cellpose).
import sys
from pathlib import Path

import numpy as np
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
model_type = sys.argv[3] if len(sys.argv) > 3 else 'bact_phase_omni'
dst.mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
from cellpose_omni import models  # noqa: E402

model = models.CellposeModel(gpu=torch.cuda.is_available(), model_type=model_type)
for p in sorted(src.glob('*.png')):
    img = np.asarray(Image.open(p).convert('L'), np.float32) / 255
    out = model.eval(img, channels=None, omni=True, rescale=None, mask_threshold=0, flow_threshold=0)
    lab = np.asarray(out[0], np.int32)
    np.save(dst / f'{p.stem}.npy', lab)
    print(p.stem, int(lab.max()), flush=True)
