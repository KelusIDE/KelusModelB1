"""Package the private KelusCorp GUI action-training experiment for Kaggle T4 x2."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

TEMPLATE = r'''import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

started = time.monotonic()
src = Path('/kaggle/working/gui-src')
src.mkdir(exist_ok=True)
FILES = __FILES__
for name, content in FILES.items():
    (src / name).write_text(content)
missing = [package for module, package in [('pyarrow', 'pyarrow'), ('PIL', 'pillow'),
           ('requests', 'requests'), ('safetensors', 'safetensors')] if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
import torch
if not torch.cuda.is_available():
    raise SystemExit('Requires a Kaggle GPU; submit with --accelerator NvidiaTeslaT4')
parents = list(Path('/kaggle/input').rglob('best.safetensors'))
if len(parents) != 1:
    raise SystemExit(f'Expected one own Aspectus 2 parent, found {len(parents)}')
parent = parents[0].parent
config = json.loads((parent / 'config.json').read_text())
if config['width'] != 768 or config['image_size'] != 160:
    raise SystemExit('Unexpected parent architecture')
out = Path('/kaggle/working/aspectus-computer-v1')
out.mkdir(exist_ok=True)
digest = hashlib.sha256()
with parents[0].open('rb') as file:
    for chunk in iter(lambda: file.read(1024 * 1024), b''):
        digest.update(chunk)
provenance = dict(parent_dataset='keluscorp/kani-aspectus-2-parent', parent_sha256=digest.hexdigest(),
                  image_size=448, max_tokens=320, steps=5000, batch_per_gpu=1, accumulate=4,
                  gpu_count=torch.cuda.device_count(), initial_lr=.00003, external_pretrained_weights=False,
                  live_actions_enabled=False, released=False)
(out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
print(json.dumps(dict(phase='preflight', gpu=torch.cuda.get_device_name(), **provenance)), flush=True)
subprocess.run([sys.executable, '-m', 'unittest', 'test_gui', '-v'], check=True, cwd=src)
# Verify the complete own-parent architecture before spending time downloading screenshots.
check = """import json,sys
from pathlib import Path
from model import initialize
from tokenizer import from_dict
p=Path(sys.argv[1]); c=json.loads((p/'config.json').read_text()); c.update(image_size=448,max_tokens=320)
classes=json.loads((p/'classes.json').read_text()); t=from_dict(json.loads(Path('tokenizer.json').read_text()))
m=initialize(p,c,t.vocab_size,len(classes.get('names',classes.get('labels',[]))))
print(json.dumps(dict(phase='parent_verified',parameters=sum(v.numel() for v in m.parameters()))),flush=True)
"""
subprocess.run([sys.executable, '-c', check, str(parent)], check=True, cwd=src)
data = Path('/kaggle/working/gui-data')
print(json.dumps(dict(phase='preparing_screenshots')), flush=True)
subprocess.run([sys.executable, '-u', 'prepare.py', '--out', str(data), '--size', '448', '--click-shards', '16'], check=True, cwd=src)
shutil.copy2(src / 'APACHE-2.0.txt', data / 'SCREENSPOT-APACHE-2.0.txt')
hours = min(7., 8.5 - (time.monotonic() - started) / 3600)
if hours < .5:
    raise SystemExit('Not enough session time remains to train; prepared data is retained.')
gpus = min(2, torch.cuda.device_count())
print(json.dumps(dict(phase='training', gpu_count=gpus, hours=round(hours,2), total_steps=5000)), flush=True)
command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}',
           'train.py', '--parent', str(parent), '--tokenizer', str(src / 'tokenizer.json'), '--data', str(data),
           '--out', str(out), '--steps', '5000', '--hours', str(hours), '--batch', '1', '--accumulate', '4']
result = subprocess.run(command, cwd=src)
if result.returncode:
    (out / 'failure.json').write_text(json.dumps(dict(state='error', exit_code=result.returncode, released=False)))
    raise SystemExit(result.returncode)
print((out / 'status.json').read_text(), flush=True)
'''


def build():
    names = ['actions.py', 'data.py', 'prepare.py', 'model.py', 'train.py', 'predict.py', 'test_gui.py']
    files = {name: (HERE / name).read_text() for name in names}
    files['kani_aspectus.py'] = (HERE.parent / 'aspectus/kani_aspectus.py').read_text()
    files['tokenizer.py'] = (ROOT / 'kelus/tokenizer.py').read_text()
    files['tokenizer.json'] = (ROOT / 'data/big-v1/tokenizer.json').read_text()
    files['APACHE-2.0.txt'] = (ROOT / 'LICENSE').read_text()
    out = HERE / 'kernel'
    out.mkdir(exist_ok=True)
    source = TEMPLATE.replace('__FILES__', repr(files))
    ast.parse(source)
    (out / 'kernel.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(
        id='keluscorp/kani-aspectus-computer-v1', title='Kani Aspectus Computer v1', code_file='kernel.py',
        language='python', kernel_type='script', is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=True, dataset_sources=['keluscorp/kani-aspectus-2-parent'], kernel_sources=[]), indent=2) + '\n')
    print(f'Built {out} ({len(source):,} bytes)')


if __name__ == '__main__':
    build()
