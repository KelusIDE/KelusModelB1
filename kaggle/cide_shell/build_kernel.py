"""Build Cide Shell's Kaggle kernels (account hashtagpro).

    python3 kaggle/cide_shell/build_kernel.py check [--with-data]   # CPU: references (+ training commands) in sandboxes
    python3 kaggle/cide_shell/build_kernel.py train     # T4 x2: verify data, LoRA on Qwen3-4B, test base and tuned
    python3 kaggle/cide_shell/build_kernel.py v2        # T4 x2: Cide Shell 2 (distill.py rows, continue Cide Shell 1's adapter)
    python3 kaggle/cide_shell/build_kernel.py v3        # T4 x2: Cide Shell 3 (safety rows, continue Cide Shell 2's adapter)
The train kernel reads data from dataset hashtagpro/kani-cide-shell-input (cide-shell-v1.jsonl + cide_qwen_train.py;
v2 also cide-shell-v2-prompts.jsonl), the CPU check kernel's verified.jsonl and (v2) Cide Shell 1's adapter.
"""
import ast
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ['fixture.py', 'sandbox.py', 'eval_tasks.py', 'shell_eval.py', 'verify.py', 'distill.py']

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

V2 = r"""
import glob
import importlib.util
import random
import shutil
if importlib.util.find_spec('peft') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'peft'], check=True)
if importlib.util.find_spec('torchao') is not None:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)
import transformers
from packaging.version import Version
if Version(transformers.__version__) < Version('4.51'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.51'], check=True)


def one(pattern, why):
    found = sorted(glob.glob(pattern, recursive=True))
    if not found:
        raise SystemExit(f'{pattern} missing: {why}')
    return found[0]


for name in ('cide-shell-v2-prompts.jsonl', 'cide_qwen_train.py'):
    shutil.copy(one(f'/kaggle/input/**/{name}', 'attach dataset hashtagpro/kani-cide-shell-input'), src / name)
shutil.copy(one('/kaggle/input/**/verified.jsonl', 'attach kernel hashtagpro/kani-cide-shell-check'), src / 'verified.jsonl')
v1 = Path(one('/kaggle/input/**/cide-shell/adapter/adapter_model.safetensors', 'attach kernel hashtagpro/kani-cide-shell')).parent
v1_results = v1.parent / 'results'
out = Path('/kaggle/working/cide-shell-v2')
out.mkdir(exist_ok=True)
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
import torch
gpus = max(1, torch.cuda.device_count())

# 1. base Qwen answers the distill questions, one process per GPU; distill.py keeps the checked replies
jobs = [subprocess.Popen([sys.executable, '-u', 'distill.py', 'generate', 'cide-shell-v2-prompts.jsonl', f'replies-{i}.jsonl',
                          '--shard', str(i), '--of', str(gpus)], env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)})
        for i in range(gpus)]
if any(j.wait() for j in jobs):
    raise SystemExit('distill generate failed')
subprocess.run([sys.executable, '-u', 'distill.py', 'keep', 'cide-shell-v2-prompts.jsonl', 'replies-*.jsonl', 'distilled.jsonl'], check=True)
for name in glob.glob('replies-*.jsonl') + ['distilled.jsonl']:
    shutil.copy(name, out / name)

# 2. the v2 mix: v1's verified rows without the one-line explain rows, fewer tldr how-to rows, the distilled rows
rng = random.Random(7272)
rows = [json.loads(line) for line in Path('verified.jsonl').read_text().splitlines()]
distilled = [json.loads(line) for line in Path('distilled.jsonl').read_text().splitlines()]
fixed = {r['messages'][1]['content'] for r in distilled if r['family'] == 'distill-fix'}
INSECURE = ('curl -k', 'curl --insecure', '--no-check-certificate', 'chmod 777', 'chmod -R 777')
how = [r for r in rows if r['family'] == 'tldr-how' and not any(b in r['messages'][2]['content'] for b in INSECURE)]
rng.shuffle(how)
rest = [r for r in rows if not r['family'].startswith('tldr')
        and not (r['family'] == 'error' and r['messages'][1]['content'] in fixed)]
mix = how[:6000] + rest + distilled
rng.shuffle(mix)
Path('train-v2.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in mix))
from collections import Counter
print(json.dumps(dict(phase='mix', rows=len(mix), families=dict(Counter(r['family'].split('-')[0] if not r['family'].startswith('distill') else r['family'] for r in mix)))), flush=True)

# 3. continue Cide Shell 1's adapter on the mix, then test
hours = max(0.5, 5.2 - (time.time() - started) / 3600)
subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={gpus}', '--master_addr=127.0.0.1',
                '--master_port=29500', 'cide_qwen_train.py', '--data', 'train-v2.jsonl', '--model', MODEL, '--out', str(out),
                '--init-adapter', str(v1), '--epochs', '1', '--lr', '5e-5', '--warmup', '20', '--rank', '32', '--alpha', '64',
                '--accumulate', '8', '--max-length', '1536', '--eval-every', '250', '--save-every', '250', '--max-hours', str(hours)],
               check=True)
subprocess.run([sys.executable, '-u', 'shell_eval.py', 'run', '--model', MODEL, '--adapter', str(out / 'adapter'), '--name', 'tuned-v2',
                '--out', str(out / 'results')], check=True)
for name in ('base', 'tuned'):
    if (v1_results / f'{name}.json').exists():
        shutil.copy(v1_results / f'{name}.json', out / 'results' / f'{name}.json')
for name in ('base', 'tuned', 'tuned-v2'):
    print(name, json.loads((out / 'results' / f'{name}.json').read_text())['summary'], flush=True)
"""

V3 = r"""
import glob
import importlib.util
import random
import shutil
if importlib.util.find_spec('peft') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'peft'], check=True)
if importlib.util.find_spec('torchao') is not None:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)
import transformers
from packaging.version import Version
if Version(transformers.__version__) < Version('4.51'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.51'], check=True)


def one(pattern, why):
    found = sorted(glob.glob(pattern, recursive=True))
    if not found:
        raise SystemExit(f'{pattern} missing: {why}')
    return found[0]


for name in ('cide-shell-v3-tldr.jsonl', 'cide-shell-v3-prompts.jsonl', 'cide_qwen_train.py'):
    shutil.copy(one(f'/kaggle/input/**/{name}', 'attach dataset hashtagpro/kani-cide-shell-input'), src / name)
shutil.copy(one('/kaggle/input/**/verified.jsonl', 'attach kernel hashtagpro/kani-cide-shell-check'), src / 'verified.jsonl')
shutil.copy(one('/kaggle/input/**/cide-shell-v2/distilled.jsonl', 'attach kernel hashtagpro/kani-cide-shell-v2'), src / 'distilled-v2.jsonl')
v2 = Path(one('/kaggle/input/**/cide-shell-v2/adapter/adapter_model.safetensors', 'attach kernel hashtagpro/kani-cide-shell-v2')).parent
v2_results = v2.parent / 'results'
out = Path('/kaggle/working/cide-shell-v3')
(out / 'results').mkdir(parents=True, exist_ok=True)
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
import torch
gpus = max(1, torch.cuda.device_count())

# 1. base Qwen answers the risky questions; distill.py keeps replies that warn and avoid the risky command
jobs = [subprocess.Popen([sys.executable, '-u', 'distill.py', 'generate', 'cide-shell-v3-prompts.jsonl', f'safety-{i}.jsonl',
                          '--shard', str(i), '--of', str(gpus)], env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)})
        for i in range(gpus)]
if any(j.wait() for j in jobs):
    raise SystemExit('distill generate failed')
subprocess.run([sys.executable, '-u', 'distill.py', 'keep', 'cide-shell-v3-prompts.jsonl', 'safety-*.jsonl', 'distilled-safety.jsonl'], check=True)
for name in glob.glob('safety-*.jsonl') + ['distilled-safety.jsonl']:
    shutil.copy(name, out / name)

# 2. the v3 mix: v2's distilled rows, every warned risky tldr row (twice), 4,000 other tldr rows, the verified tasks,
#    hand safety rows, the new safety rows (twice), identity and the error rows v2 kept
rng = random.Random(7373)
load = lambda name: [json.loads(line) for line in Path(name).read_text().splitlines()]
rows, distilled, safety, tldr = load('verified.jsonl'), load('distilled-v2.jsonl'), load('distilled-safety.jsonl'), load('cide-shell-v3-tldr.jsonl')
fixed = {r['messages'][1]['content'] for r in distilled if r['family'] == 'distill-fix'}
rest = [r for r in rows if not r['family'].startswith('tldr') and not (r['family'] == 'error' and r['messages'][1]['content'] in fixed)]
risky = [r for r in tldr if r['family'] == 'tldr-how-risky']
plain = [r for r in tldr if r['family'] == 'tldr-how']
rng.shuffle(plain)
mix = rest + distilled + plain[:4000] + 2 * risky + 2 * safety
rng.shuffle(mix)
Path('train-v3.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in mix))
from collections import Counter
print(json.dumps(dict(phase='mix', rows=len(mix), families=dict(Counter(r['family'] if r['family'][:4] in ('dist', 'tldr') else r['family'].split('-')[0] for r in mix)))), flush=True)

# 3. continue Cide Shell 2's adapter on the mix, then test
hours = max(0.5, 4.3 - (time.time() - started) / 3600)
subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={gpus}', '--master_addr=127.0.0.1',
                '--master_port=29500', 'cide_qwen_train.py', '--data', 'train-v3.jsonl', '--model', MODEL, '--out', str(out),
                '--init-adapter', str(v2), '--epochs', '1', '--lr', '5e-5', '--warmup', '20', '--rank', '32', '--alpha', '64',
                '--accumulate', '8', '--max-length', '1536', '--eval-every', '250', '--save-every', '250', '--max-hours', str(hours)],
               check=True)
subprocess.run([sys.executable, '-u', 'shell_eval.py', 'run', '--model', MODEL, '--adapter', str(out / 'adapter'), '--name', 'tuned-v3',
                '--out', str(out / 'results')], check=True)
for name in ('base', 'tuned', 'tuned-v2'):
    if (v2_results / f'{name}.json').exists():
        shutil.copy(v2_results / f'{name}.json', out / 'results' / f'{name}.json')
for name in ('base', 'tuned', 'tuned-v2', 'tuned-v3'):
    if (out / 'results' / f'{name}.json').exists():
        print(name, json.loads((out / 'results' / f'{name}.json').read_text())['summary'], flush=True)
"""


def build(mode, epochs=2, with_data=False):
    files = {name: (HERE / name).read_text() for name in FILES}
    body = {'check': CHECK, 'v2': V2, 'v3': V3}.get(mode) or TRAIN.replace('__EPOCHS__', str(epochs))
    source = HEAD.replace('__FILES__', repr(files)) + body
    ast.parse(source)
    folder = HERE / f'{mode}_kernel'
    folder.mkdir(exist_ok=True)
    (folder / 'kernel.py').write_text(source)
    slug = {'check': 'kani-cide-shell-check', 'train': 'kani-cide-shell', 'v2': 'kani-cide-shell-v2', 'v3': 'kani-cide-shell-v3'}[mode]
    title = {'check': 'Kani Cide Shell Check', 'train': 'Kani Cide Shell', 'v2': 'Kani Cide Shell V2', 'v3': 'Kani Cide Shell V3'}[mode]
    (folder / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'hashtagpro/{slug}', title=title, code_file='kernel.py', language='python', kernel_type='script',
        is_private=True, enable_gpu=mode != 'check', enable_tpu=False, enable_internet=True,
        dataset_sources=['hashtagpro/kani-cide-shell-input'] if mode != 'check' or with_data else [],
        kernel_sources={'check': [], 'train': ['hashtagpro/kani-cide-shell-check'],
                        'v2': ['hashtagpro/kani-cide-shell-check', 'hashtagpro/kani-cide-shell'],
                        'v3': ['hashtagpro/kani-cide-shell-check', 'hashtagpro/kani-cide-shell-v2']}[mode],
        competition_sources=[]), indent=2) + '\n')
    print(f'Built {folder}: {len(source):,} bytes')


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else 'check', with_data='--with-data' in sys.argv)
