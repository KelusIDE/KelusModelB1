"""Kani Otter 4.13 chat (Kaggle T4): our 306M Otter 4.13 base (9.65B pretraining tokens) chat-tuned for the first time.

Data (v3): instruct-v21 = Otter 4.12's mix with its feelings rows capped (51% -> 16%; 4.12 was too emotional), more
smol-smoltalk, OpenAssistant oasst1 and plain hand-written rows (data/make_instruct_v21.py), packed on the Mac by
kaggle/cide_instruct.py pack (tokens: hashtagpro/kani-otter-4-13-chat-v3-input; parent: hashtagpro/kani-otter-4-13-chat-input). Same recipe as the Mac's Otter 4.12 run:
12,000 steps, batch 4, lr 5e-5, cosine to a tenth. Snapshots s4000/s8000/s12000 + best.npz; a stopped session resumes
from checkpoint.pt when this kernel's own output is attached. The tests run on the Mac; nothing is deployed from here.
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
        raise SystemExit(f'{name} missing: attach dataset hashtagpro/kani-otter-4-13-chat-input')
    shutil.copy(found[0], src / name)
subprocess.run([sys.executable, '-u', str(src / 'cide_instruct.py'), 'train', '--input', '/kaggle/input',
                '--run', '/kaggle/working/otter-4-13', '--tokens', 'instruct-v21-tokens.npz',
                '--steps', '12000', '--batch', '4', '--lr', '5e-5', '--snapshots', '4000,8000,12000',
                '--max-hours', '8.5', '--log-every', '1000'], check=True)
