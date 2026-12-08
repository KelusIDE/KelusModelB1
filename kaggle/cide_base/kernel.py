"""Kani Cide Base (Kaggle, T4 x2): a code base model for Cide, so the coder starts from a model that has read a lot of
real code instead of from a mostly-English one.

It continues Otter 4.13's base (306M, 9.65B tokens of which about 10% code; this account's kernel keluscorp/kani-4-13)
on 70% code and 30% English, about 0.36B tokens a session, with a 2,048-token context (Otter read 1,024):
  - code from codeparrot/github-code-clean, only files whose repository has a permissive license (MIT, Apache 2.0,
    BSD, ISC, CC0, Unlicense): JavaScript + TypeScript 20%, HTML + CSS 14%, Python 14%, other languages 22%;
  - English from FineWeb-Edu 20% and Cosmopedia v2 10%, going on from the files Otter stopped at, so it keeps its
    English while it learns code.
Documents that share 13 words with the six benchmark test sets are dropped (contamination.npy from Otter's output).
The first session starts the run from Otter's checkpoint (`kani_advanced.py restart`: weights and optimizer kept,
learning rate warmed up again); later sessions go on from this kernel's own output. Cide 6 is then fine-tuned from the
exported kani-advanced.npz on the Mac's Cide data. Nothing is deployed from here.

Every session: dataset keluscorp/kani-cide-base-code (kani_advanced.py + kani_tokenizer.json), internet on, T4 x2.
"""
import glob
import json
from pathlib import Path
import shutil
import subprocess
import sys

FIRST_SESSION = True   # False once this kernel has an output: then it must go on from that output
HOURS = 9.5            # training hours this session (Kaggle stops a session at 12 h; preparing takes up to ~1 h)
OTTER_TOKENS = 9_649_520_640

PERMISSIVE = ['mit', 'apache-2.0', 'bsd-3-clause', 'bsd-2-clause', 'isc', 'cc0-1.0', 'unlicense']
CODE = {'repo': 'codeparrot/github-code-clean', 'prefix': 'data/', 'column': 'code'}
OTHER = ['Java', 'C', 'C++', 'C#', 'GO', 'Rust', 'PHP', 'Ruby', 'Shell', 'SQL', 'Lua', 'Perl', 'Scala', 'Haskell',
         'PowerShell', 'Dockerfile', 'Makefile', 'Batchfile', 'Julia', 'Markdown']

SETTINGS = {
    'run_dir': '/kaggle/working/cide-base',
    'tokenizer': 'kani_tokenizer.json',
    'width': 1024, 'layers': 24, 'heads': 16, 'context': 2048,
    # 9.65B (Otter) + 1.0B: the rate stays at its peak to 10.05B, then winds down to a tenth by 10.65B.
    'target_tokens': 10_650_000_000, 'decay_fraction': 0.6 / 10.65,
    'lr': 2e-4, 'min_lr_ratio': 0.1, 'rewarm_tokens': 50_000_000,
    'batch_tokens': 524_288, 'micro_batch': 2,
    'session_tokens': 450_000_000,  # a little more than a session trains on
    'hours': HOURS,
    'continue_from_previous': True,
    'decontaminate': True,
    # Otter's English cursors continue; each code source reads its own files (offsets far apart, about 880 files).
    'sources': [
        {'repo': 'HuggingFaceFW/fineweb-edu', 'prefix': 'sample/100BT/', 'share': 0.20, 'per_session': 1},
        {'repo': 'HuggingFaceTB/smollm-corpus', 'prefix': 'cosmopedia-v2/', 'share': 0.10, 'per_session': 1},
        {**CODE, 'name': 'code-js', 'share': 0.20, 'per_session': 5, 'offset': 100,
         'keep': {'language': ['JavaScript', 'TypeScript'], 'license': PERMISSIVE}},
        {**CODE, 'name': 'code-web', 'share': 0.14, 'per_session': 4, 'offset': 300,
         'keep': {'language': ['HTML', 'CSS'], 'license': PERMISSIVE}},
        {**CODE, 'name': 'code-python', 'share': 0.14, 'per_session': 8, 'offset': 500,
         'keep': {'language': ['Python'], 'license': PERMISSIVE}},
        {**CODE, 'name': 'code-other', 'share': 0.22, 'per_session': 3, 'offset': 700,
         'keep': {'language': OTHER, 'license': PERMISSIVE}},
    ],
    'prompts': [
        'def is_prime(n):\n',
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n',
        'function debounce(fn, wait) {\n',
        "import { useState } from 'react';\n\nexport default function Counter() {\n",
        'SELECT customers.name, COUNT(orders.id)',
        'The capital of France is',
    ],
}

work, src = Path('/kaggle/working'), Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('kani_advanced.py', 'kani_tokenizer.json'):
    found = sorted(glob.glob(f'/kaggle/input/**/kani-cide-base-code/**/{name}', recursive=True))
    if not found:
        raise SystemExit(f'{name} missing: attach dataset keluscorp/kani-cide-base-code')
    shutil.copy(found[0], src / name)
(src / 'settings.json').write_text(json.dumps(SETTINGS, indent=1))


def run(*args):
    subprocess.run([sys.executable, '-u', *args], cwd=src, check=True)


own = sorted(glob.glob('/kaggle/input/**/cide-base/checkpoint.pt', recursive=True))
if own:
    print('going on from', own, flush=True)
elif not FIRST_SESSION:
    raise SystemExit("This kernel's own output is not attached (kernel_sources keluscorp/kani-cide-base): stopping "
                     'instead of starting over from Otter 4.13.')
else:
    otter = []
    for path in glob.glob('/kaggle/input/**/kani-advanced/checkpoint.pt', recursive=True):
        try:
            if json.loads((Path(path).parent / 'progress.json').read_text())['tokens_seen'] == OTTER_TOKENS:
                otter.append(path)
        except (OSError, ValueError, KeyError):
            pass
    if not otter:
        raise SystemExit("Otter 4.13's 9.65B checkpoint is not attached (kernel_sources keluscorp/kani-4-13)")
    run('kani_advanced.py', 'restart', '--settings', 'settings.json', '--checkpoint', otter[0])
    shutil.copy(Path(otter[0]).parent / 'contamination.npy', Path(SETTINGS['run_dir']) / 'contamination.npy')

run('kani_advanced.py', 'prepare', '--settings', 'settings.json')
import torch  # noqa: E402  (only to count the GPUs)
gpus = max(1, torch.cuda.device_count())
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
run('-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={gpus}', '--master_addr=127.0.0.1',
    '--master_port=29500', 'kani_advanced.py', 'train', '--settings', 'settings.json')
print(json.dumps(json.loads((Path(SETTINGS['run_dir']) / 'progress.json').read_text())['history'][-1]), flush=True)
