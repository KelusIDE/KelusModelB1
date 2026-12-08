"""Kani Aspectus Broad (Kaggle GPU T4 x2): kani_aspectus.py from dataset hashtagpro/kani-aspectus-code, starting from
the first T4 run's best weights (hashtagpro/kani-aspectus output, aspectus/best.safetensors, 75M) and training on
every picture part: the Open Images upload, kani-aspectus-data (COCO, DOCCI, PD12M, DiffusionDB), Megalith-10M
(megalith1-4) and more PD12M (pd12m2-3), about 11M pictures. A stopped session continues when this kernel's own
output is attached as well. Nothing is deployed from here."""
import glob
from pathlib import Path
import shutil
import subprocess
import sys

import torch

src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('kani_aspectus.py', 'tokenizer.py', 'tokenizer.json'):
    found = sorted(p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if '/src/' not in p)
    if not found:
        raise SystemExit(f'{name} missing: attach dataset hashtagpro/kani-aspectus-code')
    shutil.copy(found[0], src / name)
gpus = torch.cuda.device_count()
if gpus == 0:
    raise SystemExit('No GPU: set the accelerator to GPU T4 x2')
launch = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}'] if gpus > 1 else [sys.executable]
subprocess.run(launch + [str(src / 'kani_aspectus.py'), 'train', '--input', '/kaggle/input', '--folder', '/kaggle/working/aspectus-broad',
                         '--init', 'aspectus/best.safetensors', '--lr', '0.0003', '--steps', '220000', '--eval-every', '4000',
                         '--source-weights', '{"coco": 2.0, "docci": 4.0, "diffusiondb": 1.5}',
                         '--hours', '11.0', '--workers', '2'], cwd=src, check=True)
