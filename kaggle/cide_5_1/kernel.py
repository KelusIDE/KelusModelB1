"""Kani Cide 5.1 (Kaggle T4): Cide 5 s20000 plus the feature websites it never saw (data/make_cide_v20.py on the Mac:
8,000 websites-v1 + 2,000 websites-big-v1 train rows, and 20% of every cide-v19 part as replay; 25,926 conversations).
Cide 5 built generic pages (a stopwatch request got a contact form): websites@4k 2/8, big 1/8 vs Cide 4.5's 6/8, 5/8.
Inputs: dataset keluscorp/kani-cide-5-1-input (cide-v20-tokens.npz + the two scripts) and the output of kernel
keluscorp/kani-cide-5 (its cide-5/s20000.npz is the starting checkpoint, linked here as parent.npz; the tokens were
packed against that file's SHA-256). One epoch: 6,500 steps, batch 4, lr 4e-5. Snapshots s3000/s5000/s6500 + best.npz;
a stopped session resumes from checkpoint.pt when this kernel's own output is attached. Tests run on the Mac.
"""
import glob
import os
from pathlib import Path
import shutil
import subprocess
import sys

src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('cide_instruct.py', 'kani_advanced.py'):
    found = sorted(p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if '/src/' not in p)
    if not found:
        raise SystemExit(f'{name} missing: attach dataset keluscorp/kani-cide-5-1-input')
    shutil.copy(found[0], src / name)
parents = sorted(glob.glob('/kaggle/input/**/cide-5/s20000.npz', recursive=True))
if not parents:
    raise SystemExit('cide-5/s20000.npz missing: attach the output of kernel keluscorp/kani-cide-5')
inputs = Path('/tmp/cide-5-1-input')  # not in /kaggle/working, so the 1.2 GB parent is not saved again as output
inputs.mkdir(parents=True, exist_ok=True)
for link, target in (('parent.npz', parents[0]), ('attached', '/kaggle/input')):
    if not (inputs / link).exists():
        os.symlink(target, inputs / link)
print(f'parent: {parents[0]}', flush=True)
subprocess.run([sys.executable, '-u', str(src / 'cide_instruct.py'), 'train', '--input', str(inputs),
                '--run', '/kaggle/working/cide-5-1', '--tokens', 'cide-v20-tokens.npz',
                '--steps', '6500', '--batch', '4', '--lr', '4e-5', '--snapshots', '3000,5000,6500',
                '--max-hours', '11', '--log-every', '1000'], check=True)
