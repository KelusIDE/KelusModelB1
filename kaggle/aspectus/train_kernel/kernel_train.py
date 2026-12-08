"""Kani Aspectus training (Kaggle GPU T4 x2): kani_aspectus.py from dataset hashtagpro/kani-aspectus-code on the
attached pictures (hashtagpro/kani-aspectus-openimages + the kani-aspectus-data output). Uses every GPU via torchrun.
A stopped session continues when this kernel's own output is attached as well. Nothing is deployed from here."""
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
subprocess.run(launch + [str(src / 'kani_aspectus.py'), 'train', '--input', '/kaggle/input', '--folder', '/kaggle/working/aspectus',
                         '--hours', '8.5', '--workers', '2'], cwd=src, check=True)
