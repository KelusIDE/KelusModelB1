"""Package a private GPU chat-tuning run; keep the completed 2B base notebook unchanged.

    python kaggle/kani_2b/build_chat_kernel.py
    kaggle kernels push -p kaggle/kani_2b/chat_kernel --accelerator NvidiaTeslaT4

Uses the hashtagpro account that owns kani-2b. No base weights are uploaded or downloaded locally.
The input dataset is prepared separately from data/instruct-v21.jsonl.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

TEMPLATE = r'''import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
ROOT = Path('/kaggle/working/chat-src')
ROOT.mkdir(exist_ok=True)
FILES = __FILES__
for name, text in FILES.items():
    (ROOT / name).write_text(text)
missing = [name for name in ('safetensors',) if importlib.util.find_spec(name) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
import torch
if not torch.cuda.is_available():
    raise SystemExit('This run requires a GPU; push with --accelerator NvidiaTeslaT4')
print(json.dumps({'phase': 'setup', 'gpu': torch.cuda.get_device_name(), 'gpu_count': torch.cuda.device_count()}), flush=True)
checkpoints = list(Path('/kaggle/input').rglob('checkpoint.pt'))
data = list(Path('/kaggle/input').rglob('instruct-v21.jsonl'))
if len(checkpoints) != 1 or len(data) != 1:
    raise SystemExit(f'Expected one attached base checkpoint and chat dataset, found {len(checkpoints)}, {len(data)}')
parent, data = checkpoints[0].parent, data[0]
out = Path('/kaggle/working/kani-2b-chat')
out.mkdir(exist_ok=True)
provenance = {'base_kernel': 'hashtagpro/kani-2b', 'base_progress': json.loads((parent / 'progress.json').read_text()),
              'dataset_sha256': hashlib.sha256(data.read_bytes()).hexdigest(), 'method': 'LoRA, assistant replies only',
              'steps': 1200, 'accum': 4, 'max_tokens': 512, 'rank': 16, 'alpha': 32, 'lr': 0.0002,
              'minutes': 450, 'validation': 48}
(out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
shutil.copy2(ROOT / 'kani_tokenizer.json', out / 'kani_tokenizer.json')
result = subprocess.run([sys.executable, '-u', str(ROOT / 'chat_tune.py'), '--model', str(parent),
                         '--tokenizer', str(ROOT / 'kani_tokenizer.json'), '--data', str(data), '--out', str(out),
                         '--steps', '1200', '--minutes', '450', '--accum', '4', '--max-tokens', '512',
                         '--save-every', '100', '--validation', '48', '--checkpointing'], cwd=ROOT)
if result.returncode:
    (out / 'failure.json').write_text(json.dumps({'state': 'error', 'exit_code': result.returncode,
                                                'note': 'Do not deploy; any prior checkpoint is for recovery only.'}))
    raise SystemExit(result.returncode)
# Training is a child process so its GPU allocations are released before loading for samples.
sys.path.insert(0, str(ROOT))
from chat import Chat
adapter = out / ('best.safetensors' if (out / 'best.safetensors').exists() else 'lora.safetensors')
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
chat = Chat(parent, 'cuda', dtype, adapter, tokenizer_path=ROOT / 'kani_tokenizer.json')
samples = []
for question in ('Hello! Who are you?', 'I bought 4 notebooks at $3 each. What did I spend?',
                 'Write a polite two-sentence message asking to move our meeting to Friday.',
                 'Explain why a metal spoon feels colder than a wooden spoon in the same room.',
                 'Give me a Python function that returns the largest item in a list.'):
    answer = chat.reply([], question, temperature=0, max_tokens=128, stream=lambda *args, **kwargs: None)
    samples.append({'question': question, 'answer': answer})
    (out / 'samples.json').write_text(json.dumps({'adapter': adapter.name, 'scored': False, 'samples': samples}, indent=2))
    print(json.dumps({'phase': 'sample', **samples[-1]}), flush=True)
print('Chat tuning complete. Review validation and generated samples before release.', flush=True)
'''


def main():
    files = {name: (HERE / name).read_text() for name in ('chat_tune.py', 'chat.py')}
    files.update({name: (HERE.parent / name).read_text() for name in ('kani_advanced.py', 'kani_tokenizer.json')})
    out = HERE / 'chat_kernel'
    out.mkdir(exist_ok=True)
    source = TEMPLATE.replace('__FILES__', repr(files))
    compile(source, 'kernel.py', 'exec')
    (out / 'kernel.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'hashtagpro/kani-2b-chat', 'title': 'Kani 2B Chat', 'code_file': 'kernel.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True,
        'dataset_sources': ['hashtagpro/kani-2b-chat-data'], 'kernel_sources': ['hashtagpro/kani-2b'],
    }, indent=2) + '\n')
    print(f'Built {out} ({len(source):,} bytes)')


if __name__ == '__main__':
    main()
