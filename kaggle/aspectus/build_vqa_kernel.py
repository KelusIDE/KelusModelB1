import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build():
    out = HERE / 'vqa_kernel'
    out.mkdir(exist_ok=True)
    sources = {name: (HERE / name).read_text() for name in ['kani_aspectus.py', 'vqa_data.py', 'prepare_vqa.py', 'train_vqa.py']}
    sources['tokenizer.py'] = (ROOT / 'kelus/tokenizer.py').read_text()
    sources['tokenizer.json'] = (ROOT / 'data/big-v1/tokenizer.json').read_text()
    script = '''import json
from pathlib import Path
import subprocess
import sys
import torch

src = Path('/kaggle/working/vqa-src')
src.mkdir(parents=True, exist_ok=True)
SOURCES = __SOURCES__
for name, text in SOURCES.items():
    (src / name).write_text(text)
if not torch.cuda.is_available():
    raise RuntimeError('This run requires a free Kaggle GPU accelerator')
parents = list(Path('/kaggle/input').glob('**/best.safetensors'))
if len(parents) != 1:
    raise RuntimeError(f'Expected one own Aspectus 2 checkpoint, found {len(parents)}')
parent = parents[0].parent
config = json.loads((parent / 'config.json').read_text())
if config['width'] != 768 or config['image_size'] != 160:
    raise RuntimeError('Unexpected parent architecture')
print(json.dumps({'phase': 'data', 'device': torch.cuda.get_device_name(0), 'parent': str(parent)}), flush=True)
data = '/kaggle/working/vqa-data'
subprocess.run([sys.executable, str(src / 'prepare_vqa.py'), '--out', data], check=True, cwd=src)
print(json.dumps({'phase': 'training', 'total_steps': 6000}), flush=True)
subprocess.run([sys.executable, str(src / 'train_vqa.py'), '--parent', str(parent),
                '--tokenizer', str(src / 'tokenizer.json'), '--data', data,
                '--out', '/kaggle/working/aspectus-vqa', '--steps', '6000', '--hours', '9'], check=True, cwd=src)
'''
    (out / 'kernel.py').write_text(script.replace('__SOURCES__', repr(sources)))
    metadata = dict(id='keluscorp/kani-aspectus-visual-questions', title='Kani Aspectus Visual Questions',
                    code_file='kernel.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=['keluscorp/kani-aspectus-2-parent'], kernel_sources=[], competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return out


if __name__ == '__main__':
    print(build())
