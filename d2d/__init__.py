"""DNA to Display: agent-guided preparation, training setup, QC and analysis for any image + genotype dataset."""
import os
from pathlib import Path

# Before numpy loads. OpenBLAS otherwise starts one thread per core, each with its own
# buffers; on a machine short of memory the allocation fails and the work stalls. The
# memory level (resources.py) lowers this further when a stage has to be retried.
_level = os.environ.get('D2D_MEMORY_LEVEL', '0')
_threads = {'0': '4', '1': '2', '2': '1'}.get(_level, '4')
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, _threads)

# Every model the segmentation zoo downloads lands inside the project (models/segmentation_zoo),
# never in the user's profile: Hugging Face, Cellpose, torch hub and micro-SAM all read these
# before their first download. Set here, before any of them is imported.
ZOO_DIR = Path(__file__).resolve().parent.parent / 'models' / 'segmentation_zoo'
for _k, _sub in (('HF_HOME', 'huggingface'), ('CELLPOSE_LOCAL_MODELS_PATH', 'cellpose'),
                 ('TORCH_HOME', 'torch'), ('MICROSAM_CACHEDIR', 'micro_sam'), ('BIOIMAGEIO_CACHE_PATH', 'bioimageio'),
                 ('TIATOOLBOX_HOME', 'tiatoolbox')):
    os.environ.setdefault(_k, str(ZOO_DIR / _sub))
