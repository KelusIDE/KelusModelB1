"""Build Cide Shell's Kaggle kernels (account hashtagpro).

    python3 kaggle/cide_shell/build_kernel.py check [--with-data]   # CPU: references (+ training commands) in sandboxes
    python3 kaggle/cide_shell/build_kernel.py train     # T4 x2: verify data, LoRA on Qwen3-4B, test base and tuned
The train kernel reads data from dataset hashtagpro/kani-cide-shell-input (cide-shell-v1.jsonl + cide_qwen_train.py).
"""
import ast
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ['fixture.py', 'sandbox.py', 'eval_tasks.py', 'shell_eval.py', 'verify.py']

HEAD = r'''import json
import os
from pathlib import Path
import subprocess
import sys
import time

started = time.time()
src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
FILES = __FILES__
for name, text in FILES.items():
    (src / name).write_text(text)
os.chdir(src)
'''

CHECK = r'''
subprocess.run([sys.executable, '-u', 'shell_eval.py', 'check'], check=False)
import glob
data = sorted(glob.glob('/kaggle/input/**/cide-shell-v1.jsonl', recursive=True))
if data:
    subprocess.run([sys.executable, '-u', 'verify.py', data[0], '/kaggle/working/verified.jsonl'], check=True)
'''

TRAIN = r'''
import glob
import importlib.util
import shutil
if importlib.util.find_spec('peft') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'peft'], check=True)
if importlib.util.find_spec('torchao') is not None:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)
import transformers
from packaging.version import Version
if Version(transformers.__version__) < Version('4.51'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.51'], check=True)
for name in ('cide-shell-v1.jsonl', 'cide_qwen_train.py'):
    found = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))
    if not found:
        raise SystemExit(f'{name} missing: attach dataset hashtagpro/kani-cide-shell-input')
    shutil.copy(found[0], src / name)
out = Path('/kaggle/working/cide-shell')
out.mkdir(exist_ok=True)
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
verified = sorted(glob.glob('/kaggle/input/**/verified.jsonl', recursive=True))
if verified:  # checked by the CPU kernel hashtagpro/kani-cide-shell-check on the same data
    shutil.copy(verified[0], src / 'train.jsonl')
else:
    subprocess.run([sys.executable, '-u', 'verify.py', 'cide-shell-v1.jsonl', 'train.jsonl'], check=True)
subprocess.run([sys.executable, '-u', 'shell_eval.py', 'run', '--model', MODEL, '--name', 'base', '--out', str(out / 'results')], check=True)
import torch
gpus = max(1, torch.cuda.device_count())
hours = max(1.0, 10.8 - (time.time() - started) / 3600 - 0.9)
subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={gpus}', '--master_addr=127.0.0.1',
                '--master_port=29500', 'cide_qwen_train.py', '--data', 'train.jsonl', '--model', MODEL, '--out', str(out),
                '--epochs', '__EPOCHS__', '--lr', '1e-4', '--rank', '32', '--alpha', '64', '--accumulate', '8', '--max-length', '1536',
                '--eval-every', '500', '--save-every', '250', '--max-hours', str(hours)], check=True)
subprocess.run([sys.executable, '-u', 'shell_eval.py', 'run', '--model', MODEL, '--adapter', str(out / 'adapter'), '--name', 'tuned',
                '--out', str(out / 'results')], check=True)
for name in ('base', 'tuned'):
    print(name, json.loads((out / 'results' / f'{name}.json').read_text())['summary'], flush=True)
'''


def build(mode, epochs=2, with_data=False):
    files = {name: (HERE / name).read_text() for name in FILES}
    body = CHECK if mode == 'check' else TRAIN.replace('__EPOCHS__', str(epochs))
    source = HEAD.replace('__FILES__', repr(files)) + body
    ast.parse(source)
    folder = HERE / f'{mode}_kernel'
    folder.mkdir(exist_ok=True)
    (folder / 'kernel.py').write_text(source)
    slug = 'kani-cide-shell-check' if mode == 'check' else 'kani-cide-shell'
    title = 'Kani Cide Shell Check' if mode == 'check' else 'Kani Cide Shell'
    (folder / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'hashtagpro/{slug}', title=title, code_file='kernel.py', language='python', kernel_type='script',
        is_private=True, enable_gpu=mode == 'train', enable_tpu=False, enable_internet=True,
        dataset_sources=['hashtagpro/kani-cide-shell-input'] if mode == 'train' or with_data else [],
        kernel_sources=['hashtagpro/kani-cide-shell-check'] if mode == 'train' else [], competition_sources=[]), indent=2) + '\n')
    print(f'Built {folder}: {len(source):,} bytes')


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else 'check', with_data='--with-data' in sys.argv)
