"""Kani Pixels Broad v4 training (Kaggle TPU v5e-8): pixels_tpu.py from dataset hashtagpro/kani-pixels-tpu-code, with
Kani Otter 4.13 + the Kani Pixels v3 parent from hashtagpro/kani-pixels-tpu-weights, on the Kani Aspectus picture parts
(kani-aspectus-data / -megalithN / -pd12mN outputs + the Open Images upload). A stopped session continues when this
kernel's own output is attached as well; hashtagpro/pixels-broad-v4 holds the first session's checkpoint (one H100
session on Modal), and --phase-lr starts a new warmup + cosine phase on top of its finished plan. This launcher never imports JAX, so the TPU stays free for the trainer.
Nothing is deployed from here."""
import glob
from pathlib import Path
import subprocess
import sys

src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('pixels_tpu.py', 'aspectus_tpu.py', 'tokenizer.py'):
    found = sorted(glob.glob(f'/kaggle/input/**/kani-pixels-tpu-code/**/{name}', recursive=True)
                   or glob.glob(f'/kaggle/input/**/kani-pixels-tpu-code*/{name}', recursive=True))
    if not found:
        raise SystemExit(f'{name} missing: attach dataset hashtagpro/kani-pixels-tpu-code')
    (src / name).write_bytes(Path(found[0]).read_bytes())
subprocess.run([sys.executable, '-u', str(src / 'pixels_tpu.py'), 'train', '--input', '/kaggle/input',
                '--folder', '/kaggle/working/pixels-broad-v4', '--hours', '8.3', '--plan-hours', '8.3',
                '--phase-lr', '5e-5'], cwd=src, check=True)
