"""Kani Shape 2 (Kaggle T4): Kani Shape 1 (19.3M, rotary) taught painted shape programs (mat/use/paint lines -> PBR
materials) that web/src/shape/engine.mjs builds and exports as .glb for games. Data: data/make_shapes2.py on the Mac
(40 detailed game kinds + 154 painted Shape 1 kinds; every program built by data/check_shapes2.mjs, 0 failures), packed by
kaggle/cide_instruct.py pack (dataset keluscorp/kani-shape-2-input: parent.npz with its rotary context set to 2,048 +
shapes2-v1-tokens.npz + the two scripts). 20,000 steps, batch 16, lr 3e-4, cosine to a tenth; snapshots s10000/s20000 +
best.npz. Tests (kelus.shape2_eval) run on the Mac; the model's programs are parsed there, never run as code.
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
        raise SystemExit(f'{name} missing: attach dataset keluscorp/kani-shape-2-input')
    shutil.copy(found[0], src / name)
subprocess.run([sys.executable, '-u', str(src / 'cide_instruct.py'), 'train', '--input', '/kaggle/input',
                '--run', '/kaggle/working/shape-2', '--tokens', 'shapes2-v1-tokens.npz',
                '--steps', '20000', '--batch', '16', '--lr', '3e-4', '--snapshots', '10000,20000',
                '--max-hours', '11', '--log-every', '1000', '--validation-examples', '500'], check=True)
