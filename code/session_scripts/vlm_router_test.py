# Router test: can a small open vision-language model (LFM2-VL-1.6B by default, already in the
# Hugging Face cache) say what kind of biological image a dataset holds, so d2d can send it to
# the right specialist segmenter? Three prepared images from each of five d2d datasets.
# Writes
# results/playground/segmentation_zoo/router.csv.
#   uv run --extra segmentation python code/session_scripts/vlm_router_test.py
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from d2d.project import Dataset                                      # noqa: E402

OUT = ROOT / 'results' / 'playground' / 'segmentation_zoo'
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['cells or nuclei (microscopy)', 'tissue section (histology)', 'plant root cross-section',
           'whole plant or leaves', 'seed, grain or kernel', 'whole animal X-ray or CT', 'insect or small organism',
           'electron microscopy', 'other']
TRUTH = {'impc_bcm_raw': 'whole animal X-ray or CT', 'test_mexmagic': 'plant root cross-section',
         'test_seeds': 'seed, grain or kernel', 'test_widiv': 'plant root cross-section',
         'test_ril_v5': 'plant root cross-section'}
PROMPT = ('You are helping an image-analysis pipeline choose a segmentation model. Look at this biological image. '
          'Answer with JSON only: {"image_type": one of ' + json.dumps(CLASSES) + ', '
          '"structures": [up to 6 visible structures worth measuring, short names], "background": "light" or "dark"}')

from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

# Qwen3-VL-2B (4.4 GB in bf16) fails on this CPU's bf16 kernels and does not fit the 4 GB GPU, so
# the default is LiquidAI's LFM2-VL-1.6B in fp16 on the GPU; ROUTER_MODEL picks another cached model.
import os
name = os.environ.get('ROUTER_MODEL', 'LiquidAI/LFM2-VL-1.6B')
dev = os.environ.get('ROUTER_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
t0 = time.time()
processor = AutoProcessor.from_pretrained(name, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(name, local_files_only=True,
                                                    dtype=torch.float16 if dev == 'cuda' else torch.bfloat16).to(dev).eval()
print(f'loaded in {time.time() - t0:.0f} s', flush=True)

rows = []
for ds_name, truth in TRUTH.items():
    ds = Dataset(ds_name)
    meta = pd.read_csv(ds.scaled_metadata_path())
    for f in meta.scaled_filename.sample(3, random_state=1):
        img = Image.open(ds.scaled_dir() / f).convert('RGB').resize((448, 448))
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': PROMPT}]}]
        inputs = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors='pt').to(dev)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        text = processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r'\{.*\}', text, re.S)
        try:
            ans = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            ans = {}
        rows.append({'dataset': ds_name, 'image': f, 'truth': truth, 'answer': ans.get('image_type'),
                     'correct': ans.get('image_type') == truth, 'structures': '; '.join(ans.get('structures', [])),
                     'background': ans.get('background'), 'seconds': round(time.time() - t0, 1), 'raw': text.strip()[:300]})
        print(ds_name, '|', ans.get('image_type'), '|', ans.get('structures'), f'| {rows[-1]["seconds"]} s', flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / 'router.csv', index=False)
print('correct', int(df.correct.sum()), 'of', len(df))
