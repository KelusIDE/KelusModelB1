"""Kani 2B on Kaggle's TPU v5e-8 (hashtagpro): writes kaggle/kani_2b/kernel/ (kernel.py + kernel-metadata.json).

Kani 2B is Otter 4.13's base (306M: 1024 wide, 24 layers, 9.65B tokens) grown to 2,021,986,304 parameters (2048 wide,
32 heads, 40 layers) by kani_advanced.py's grow: widened 2x by HyperCloning and deepened with zero-started block copies,
so it starts out giving exactly Otter 4.13's outputs, then trains on new English-heavy text (FineWeb-Edu, Cosmopedia,
code; documents sharing 13 words with the six benchmark tests dropped) with kani_tpu.py, its weights and Adam state
split across the 8 chips. No pretrained weights from anyone else: Otter 4.13 itself was trained from random.

The first session grows the model from dataset hashtagpro/kani-2b-start (otter-4-13-base.npz, otter-4-13-progress.json,
contamination.npy); later sessions continue from this kernel's own output (kani-2b/checkpoint.pt + optimizer.pt), so
build them with --resume (adds the kernel itself to kernel_sources).

    python3 kaggle/kani_2b/build_kernel.py [--resume]
    KAGGLE_API_TOKEN=... kaggle kernels push -p kaggle/kani_2b/kernel --accelerator TpuV5E8
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE = HERE.parent

SETTINGS = {
    'run_dir': '/kaggle/working/kani-2b',
    'data_dir': '/tmp/kani-2b-data',
    'width': 2048, 'layers': 40, 'heads': 32, 'context': 1024,
    'target_tokens': 30_000_000_000,   # from 9.65B: the rate stays up to 24B, then winds down to 30B
    'batch_tokens': 524_288,
    'lr': 2e-4, 'min_lr_ratio': 0.1, 'decay_fraction': 0.2, 'rewarm_tokens': 200_000_000,
    'weight_decay': 0.1,
    'micro_batch': 4,                  # only the validation windows follow it (as in Otter 4.13's runs)
    'tpu_micro_batch': 8,              # sequences per chip at once; the kernel retries with 4, then 2, if XLA runs out of memory
    'hours': 8.0,                      # Kaggle stops TPU sessions at 9 hours
    'checkpoint_minutes': 120,         # a checkpoint is 16 GB: four a session
    'eval_every': 250, 'eval_batches': 16,
    'continue_from_previous': True,
    'decontaminate': True,
    'widen_noise': 0.1,
    'sources': [  # the checkpoint's own file cursors (next_file) decide where text starts; offsets are unused
        {'repo': 'HuggingFaceFW/fineweb-edu', 'prefix': 'sample/100BT/', 'share': 0.65, 'per_session': 1, 'offset': 5},
        {'repo': 'HuggingFaceTB/smollm-corpus', 'prefix': 'cosmopedia-v2/', 'share': 0.25, 'per_session': 2, 'offset': 18},
        {'repo': 'codeparrot/github-code-clean', 'prefix': 'data/', 'column': 'code', 'share': 0.10, 'per_session': 1, 'offset': 5},
    ],
}

TEMPLATE = r'''"""Kani 2B (TPU v5e-8): Otter 4.13 grown to 2.02B parameters, trained on with its weights split across 8 chips.
Built by kaggle/kani_2b/build_kernel.py from kaggle/kani_advanced.py and kaggle/kani_tpu.py (embedded below)."""
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'  # PyTorch only reads and writes checkpoints: keep it off the TPU
started = time.time()
FILES = __FILES__
SETTINGS = __SETTINGS__
for name, text in FILES.items():
    Path(name).write_text(text, encoding='utf-8')
SETTINGS['tokenizer'] = 'kani_tokenizer.json'

import importlib.util
import urllib.request
urllib.request.urlopen('https://huggingface.co', timeout=30)
if importlib.util.find_spec('torch') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu'], check=True)
missing = [name for name in ('pyarrow', 'huggingface_hub') if importlib.util.find_spec(name) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
check = subprocess.run([sys.executable, '-c', 'import jax; d = jax.devices(); print("JAX", jax.__version__, "|", len(d), "x", d[0].device_kind, d[0].platform)'],
                       capture_output=True, text=True)
print(check.stdout or check.stderr[-2000:], flush=True)
if 'tpu' not in check.stdout:
    raise SystemExit('No TPU: push with --accelerator TpuV5E8.')
subprocess.run(['bash', '-c', 'free -g | head -2; nproc; df -h /kaggle/working /tmp | tail -2'])

Path('settings.json').write_text(json.dumps(SETTINGS))
sys.path.insert(0, '.')
import kani_advanced as ka
settings = ka.load_settings('settings.json')
if ka.find_file(settings, 'checkpoint.pt') is None:
    base = sorted(glob.glob('/kaggle/input/**/otter-4-13-base.npz', recursive=True))
    progress = sorted(glob.glob('/kaggle/input/**/otter-4-13-progress.json', recursive=True))
    if not (base and progress):
        raise SystemExit('No kani-2b checkpoint and no Otter 4.13 start: attach dataset hashtagpro/kani-2b-start')
    print(f'growing Otter 4.13 ({base[0]}) to 2B', flush=True)
    subprocess.run([sys.executable, '-u', 'kani_advanced.py', 'grow', '--settings', 'settings.json', '--base', base[0],
                    '--progress', progress[0]], check=True)

for micro in (SETTINGS['tpu_micro_batch'], 4, 2):
    hours = 8.0 - (time.time() - started) / 3600
    Path('settings.json').write_text(json.dumps({**SETTINGS, 'tpu_micro_batch': micro, 'hours': round(hours, 2)}))
    print(f'training: tpu_micro_batch {micro}, {hours:.2f} hours', flush=True)
    process = subprocess.Popen([sys.executable, '-u', 'kani_tpu.py', 'train', '--settings', 'settings.json'],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail, trained = [], False
    for line in process.stdout:
        print(line, end='', flush=True)
        tail = (tail + [line])[-200:]
        trained = trained or '"tokens_per_second"' in line
    process.wait()
    if process.returncode == 0:
        break
    text = ''.join(tail)
    if trained or not any(word in text for word in ('RESOURCE_EXHAUSTED', 'Out of memory', 'out of memory', 'OOM')):
        raise SystemExit(f'kani_tpu.py stopped (exit {process.returncode}): see above')
    print(f'XLA ran out of memory at tpu_micro_batch {micro}: trying fewer', flush=True)
else:
    raise SystemExit('out of memory even at tpu_micro_batch 2')
print(json.dumps(json.loads(Path('/kaggle/working/kani-2b/status.json').read_text())), flush=True)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help="attach this kernel's latest output (sessions after the first)")
    args = parser.parse_args()
    files = {name: (KAGGLE / name).read_text(encoding='utf-8') for name in ('kani_advanced.py', 'kani_tpu.py', 'kani_tokenizer.json')}
    out = HERE / 'kernel'
    out.mkdir(exist_ok=True)
    text = TEMPLATE.replace('__FILES__', repr(files)).replace('__SETTINGS__', repr(SETTINGS))
    compile(text, 'kernel.py', 'exec')
    (out / 'kernel.py').write_text(text, encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'hashtagpro/kani-2b', 'title': 'Kani 2B', 'code_file': 'kernel.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': False, 'enable_tpu': True, 'enable_internet': True,
        'dataset_sources': ['hashtagpro/kani-2b-start'], 'kernel_sources': ['hashtagpro/kani-2b'] if args.resume else [],
    }, indent=2) + '\n')
    print(f'wrote {out}/kernel.py ({len(text):,} bytes){" (resume)" if args.resume else ""}')


if __name__ == '__main__':
    main()
