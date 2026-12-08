"""Kani Pixels Broad v4 training on Kaggle T4 x2: pixels_tpu.py from dataset hashtagpro/kani-pixels-tpu-code, with
Kani Otter 4.13 + the Kani Pixels v3 parent from hashtagpro/kani-pixels-tpu-weights, on the Kani Aspectus picture parts.
hashtagpro/pixels-broad-v4 holds the first session's checkpoint (one H100 session on Modal); --phase-lr starts a new
warmup + cosine phase on top of its finished plan. A stopped session continues when this kernel's own output is
attached as well. T4s have no fast bfloat16: float16 matmuls with loss scaling, and each batch of 128 is split in 4
slices to fit 16 GB. Internet is on only to install a CUDA JAX when the image has none. Nothing is deployed from here."""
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

check = 'import jax; d = jax.devices(); print(jax.__version__, d); assert d[0].platform == "gpu"'
if subprocess.run([sys.executable, '-c', check]).returncode:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax[cuda12]==0.7.2'], check=True)
    subprocess.run([sys.executable, '-c', check], check=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])
subprocess.run([sys.executable, '-u', str(src / 'pixels_tpu.py'), 'train', '--input', '/kaggle/input',
                '--folder', '/kaggle/working/pixels-broad-v4', '--hours', '11.3', '--plan-hours', '11.3',
                '--phase-lr', '5e-5', '--matmul', 'float16', '--accum', '4', '--workers', '3', '--require-tpu', '0'],
               cwd=src, check=True)
