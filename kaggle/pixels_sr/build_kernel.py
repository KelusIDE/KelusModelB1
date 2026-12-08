"""Writes kaggle/pixels_sr/kernel/ (Kaggle script kernel hashtagpro/kani-pixels-upscalers): train_sr.py is embedded, so no
code dataset is needed. T4 x2: sr1 (64 -> 256 diffusion) on GPU 0 and sr2 (x4 fast upscaler) on GPU 1 at the same time.
Attach this kernel's own earlier output to continue a stopped session.

    python3 -I kaggle/pixels_sr/build_kernel.py && kaggle kernels push -p kaggle/pixels_sr/kernel --accelerator NvidiaTeslaT4
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = base64.b64encode((HERE / 'train_sr.py').read_bytes()).decode()
code = f'''"""Kani Pixels upscalers on Kaggle T4 x2 (built by kaggle/pixels_sr/build_kernel.py; trainer = kaggle/pixels_sr/train_sr.py).
COCO 2017 full-size photos from the attached awsaf49/coco-2017-dataset. Nothing is deployed from here."""
import base64, os, subprocess, sys, time
from pathlib import Path
src = Path('/kaggle/working/src'); src.mkdir(parents=True, exist_ok=True)
(src / 'train_sr.py').write_bytes(base64.b64decode({source!r}))
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])
common = ['--images', '/kaggle/input', '--resume-from', '/kaggle/input', '--hours', '10.3', '--workers', '2']
jobs = {{
    'sr1': ['sr1', '--out', '/kaggle/working/sr1', '--device', 'cuda:0', '--batch', '8', '--lr', '2e-4'],
    'sr2': ['sr2', '--out', '/kaggle/working/sr2', '--device', 'cuda:1', '--batch', '16', '--lr', '2e-4', '--gan-after-hours', '7.5', '--eval-every', '2000'],
}}
running = {{}}
for name, extra in jobs.items():
    log = open(f'/kaggle/working/{{name}}.log', 'w')
    running[name] = (subprocess.Popen([sys.executable, '-u', str(src / 'train_sr.py'), *extra, *common], stdout=log, stderr=subprocess.STDOUT, env={{**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}}), log)
shown = {{name: 0 for name in jobs}}
while any(p.poll() is None for p, _ in running.values()):
    time.sleep(300)
    for name in jobs:
        lines = Path(f'/kaggle/working/{{name}}.log').read_text(errors='replace').splitlines()
        for line in lines[shown[name]:][-3:]:
            print(name, line, flush=True)
        shown[name] = len(lines)
codes = {{name: p.wait() for name, (p, _) in running.items()}}
for name in jobs:
    print(name, 'exit', codes[name], '|', ' / '.join(Path(f'/kaggle/working/{{name}}.log').read_text(errors='replace').splitlines()[-4:]), flush=True)
if any(codes.values()):
    raise SystemExit(f'trainer failed: {{codes}}')
'''
(HERE / 'kernel' / 'kernel_sr.py').write_text(code)
(HERE / 'kernel' / 'kernel-metadata.json').write_text(json.dumps({
    'id': 'hashtagpro/kani-pixels-upscalers', 'title': 'Kani Pixels Upscalers', 'code_file': 'kernel_sr.py', 'language': 'python',
    'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False,
    'dataset_sources': ['awsaf49/coco-2017-dataset'], 'kernel_sources': [], 'competition_sources': []}, indent=2) + '\n')
print('wrote', HERE / 'kernel')
