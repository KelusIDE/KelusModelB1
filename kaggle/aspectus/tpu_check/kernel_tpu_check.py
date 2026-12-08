"""Kani Aspectus 2 TPU check (20 minutes: speed, memory, validation on a real TPU): aspectus_tpu.py from dataset hashtagpro/kani-aspectus-code on every
attached picture part (Open Images upload + the kani-aspectus-data / -megalithN / -pd12mN outputs). A stopped session
continues when this kernel's own output is attached as well. This launcher never imports JAX, so the TPU stays free
for the trainer. Nothing is deployed from here."""
import glob
from pathlib import Path
import subprocess
import sys

src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('aspectus_tpu.py', 'tokenizer.py', 'tokenizer.json'):
    found = sorted(p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if '/src/' not in p)
    if not found:
        raise SystemExit(f'{name} missing: attach dataset hashtagpro/kani-aspectus-code')
    (src / name).write_bytes(Path(found[0]).read_bytes())
subprocess.run([sys.executable, '-u', str(src / 'aspectus_tpu.py'), 'train', '--input', '/kaggle/input',
                '--folder', '/kaggle/working/check', '--hours', '0.35', '--plan-hours', '16.5', '--eval-every', '400'], cwd=src, check=True)
