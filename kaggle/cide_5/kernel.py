"""Kani Cide 5 (Kaggle T4): a coder trained once, from the 306M Otter 4.13 base (9.65B pretraining tokens, 10% code),
on every Cide skill together (data/make_cide_v19.py on the Mac: Python, JavaScript/TypeScript, 19 languages, CRUD
contracts, Kel, websites, React, shell commands; 79,632 conversations). Cide 4.6-4.9 were fine-tunes stacked on Cide 4.5
and each lost skills; this one starts over. Packed on the Mac by kaggle/cide_instruct.py pack (dataset
keluscorp/kani-cide-5-input: parent.npz with its rotary context set to 4,096 + cide-v19-tokens.npz + the two scripts).
One epoch: 20,000 steps, batch 4, lr 8e-5, cosine to a tenth. Snapshots s10000/s15000/s20000 + best.npz; a stopped
session resumes from checkpoint.pt when this kernel's own output is attached. Tests run on the Mac; nothing is
deployed from here.
"""
import glob
from pathlib import Path
import shutil
import subprocess
import sys

src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('cide_instruct.py', 'kani_advanced.py'):
    found = sorted(p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if '/src/' not in p)
    if not found:
        raise SystemExit(f'{name} missing: attach dataset keluscorp/kani-cide-5-input')
    shutil.copy(found[0], src / name)
subprocess.run([sys.executable, '-u', str(src / 'cide_instruct.py'), 'train', '--input', '/kaggle/input',
                '--run', '/kaggle/working/cide-5', '--tokens', 'cide-v19-tokens.npz',
                '--steps', '20000', '--batch', '4', '--lr', '8e-5', '--snapshots', '10000,15000,20000',
                '--max-hours', '11', '--log-every', '1000'], check=True)
