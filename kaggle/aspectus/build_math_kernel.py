import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build():
    out = HERE / 'math_kernel'
    out.mkdir(exist_ok=True)
    sources = {name: (HERE / name).read_text() for name in
               ['kani_aspectus.py', 'vqa_data.py', 'train_vqa.py', 'math_data.py', 'train_math.py']}
    sources['tokenizer.py'] = (ROOT / 'kelus/tokenizer.py').read_text()
    sources['tokenizer.json'] = (ROOT / 'data/big-v1/tokenizer.json').read_text()
    sources['test_aspectus_math.py'] = (ROOT / 'tests/test_aspectus_math.py').read_text()
    script = '''import json
from pathlib import Path
import subprocess
import sys
import torch

src = Path('/kaggle/working/math-src')
src.mkdir(parents=True, exist_ok=True)
SOURCES = __SOURCES__
for name, text in SOURCES.items():
    (src / name).write_text(text)
if not torch.cuda.is_available():
    raise RuntimeError('This run requires a free Kaggle GPU accelerator')
parents = list(Path('/kaggle/input').glob('**/aspectus-vqa/latest.safetensors'))
if len(parents) != 1:
    raise RuntimeError(f'Expected one own evaluated Aspectus VQA checkpoint, found {len(parents)}')
parent = parents[0].parent
replay = parent.parent / 'vqa-data'
if not (replay / 'index.jsonl').is_file():
    raise RuntimeError('Original photo-question replay data is missing')
config = json.loads((parent / 'config.json').read_text())
if config['width'] != 768 or config['image_size'] != 160:
    raise RuntimeError('Unexpected parent architecture')
print(json.dumps(dict(phase='preflight', device=torch.cuda.get_device_name(0), parent=str(parent))), flush=True)
subprocess.run([sys.executable, '-m', 'unittest', 'test_aspectus_math', '-v'], check=True, cwd=src)
sys.path.insert(0, str(src))
from math_data import prepare
data = Path('/kaggle/working/math-data')
prepare(data)
print(json.dumps(dict(phase='training_start', total_steps=6000)), flush=True)
subprocess.run([sys.executable, str(src / 'train_math.py'), '--parent', str(parent),
                '--tokenizer', str(src / 'tokenizer.json'), '--data', str(data), '--replay', str(replay),
                '--out', '/kaggle/working/aspectus-math', '--steps', '6000', '--hours', '8.5'], check=True, cwd=src)
'''.replace('__SOURCES__', repr(sources))
    ast.parse(script)
    (out / 'kernel.py').write_text(script)
    metadata = dict(id='keluscorp/kani-aspectus-math-v1', title='Kani Aspectus Math v1',
                    code_file='kernel.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=False, dataset_sources=[],
                    kernel_sources=['keluscorp/kani-aspectus-visual-questions'], competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return out


if __name__ == '__main__':
    print(build())
