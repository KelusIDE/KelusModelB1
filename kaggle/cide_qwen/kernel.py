"""Cide on Qwen2.5-Coder-1.5B-Instruct (Kaggle, T4 x2): LoRA fine-tuning on Cide's data.

v3.1 (2026-11-29): continues from v3's adapter (adapter_config.json + adapter_model.safetensors in the dataset) on
cide-qwen-v3-1.jsonl (data/make_cide_qwen_v3_1.py: 1,440 games of six new kinds from data/make_games_v2.py, 1,000 v3
games, and a replay aimed at what v3 forgot: commands, React, follow-ups, big pages), at half v1's learning rate.
v3 continued v2 on 2,304 canvas arcade games (data/make_cide_qwen_v3.py). v2 continued v1 on every terminal-command
row (data/make_cide_qwen_v2.py). v1 trained a fresh adapter on cide-qwen-v1.jsonl (data/make_cide_qwen.py).
Dataset keluscorp/kani-cide-qwen-input holds those files and cide_qwen_train.py. The base model downloads from Hugging Face (public, Apache 2.0; no token is used here). Output:
cide-qwen/adapter (PEFT LoRA, ~150 MB), metrics.jsonl, done.json. The Mac converts the adapter for MLX
(kaggle/cide_qwen/peft_to_mlx.py) and runs Cide's tests; nothing is deployed from here.
"""
import glob
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

if importlib.util.find_spec('peft') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'peft'], check=True)
# Kaggle's image has torchao 0.10, which PEFT refuses to load beside ("only versions above 0.16.0"); LoRA here does
# not use it, so it goes.
if importlib.util.find_spec('torchao') is not None:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)

src = Path('/kaggle/working/src')
src.mkdir(parents=True, exist_ok=True)
for name in ('cide_qwen_train.py', 'cide-qwen-v3-1.jsonl', 'adapter_config.json', 'adapter_model.safetensors'):
    found = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))
    if not found:
        raise SystemExit(f'{name} missing: attach dataset keluscorp/kani-cide-qwen-input')
    shutil.copy(found[0], src / name)
(src / 'init-adapter').mkdir(exist_ok=True)
for name in ('adapter_config.json', 'adapter_model.safetensors'):
    shutil.move(src / name, src / 'init-adapter' / name)

import torch  # noqa: E402  (only to count the GPUs)
gpus = max(1, torch.cuda.device_count())
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={gpus}',
                '--master_addr=127.0.0.1', '--master_port=29500', str(src / 'cide_qwen_train.py'),
                '--data', str(src / 'cide-qwen-v3-1.jsonl'), '--out', '/kaggle/working/cide-qwen',
                '--epochs', '1', '--lr', '5e-5', '--init-adapter', str(src / 'init-adapter'), '--rank', '32', '--alpha', '64', '--accumulate', '16',
                '--max-hours', '10.5'], cwd=src, check=True)
