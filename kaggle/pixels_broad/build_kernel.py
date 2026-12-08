import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def build(resume_from=None, output=None, recovery_files=None):
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sources = {
        'train.py': (here / 'train.py').read_text(),
        'kani_pixels_v3.py': (root / 'kaggle/kani_pixels_v3.py').read_text(),
        'tokenizer.py': (root / 'kelus/tokenizer.py').read_text(),
        'tokenizer.json': (root / 'data/big-v1/tokenizer.json').read_text(),
    }
    if resume_from:
        sources['resume.py'] = (here / 'resume.py').read_text()
        sources['test_pixels_broad.py'] = (root / 'tests/test_pixels_broad.py').read_text()
    script = '''import json
import os
from pathlib import Path
import subprocess
import sys
import torch

if not torch.cuda.is_available():
    raise RuntimeError('This run requires a free Kaggle GPU')
src = Path('/kaggle/working/broad-src')
src.mkdir(exist_ok=True)
SOURCES = __SOURCES__
for name, value in SOURCES.items():
    (src / name).write_text(value)
parents = list(Path('/kaggle/input').glob('**/kani-pixels-v3.npz'))
if len(parents) != 1:
    raise RuntimeError(f'Expected exactly one own Kani Pixels v3 parent, found {len(parents)}')
print(json.dumps(dict(phase='prepare', device=torch.cuda.get_device_name(0), parent=str(parents[0]))), flush=True)
sys.path.insert(0, str(src))
import train
config = json.loads(parents[0].with_suffix('.json').read_text())
td = json.loads((src / 'tokenizer.json').read_text())
tokenizer = train.BPETokenizer(td['merges'], td.get('version', 1))
config.update(context=96, vocab_size=tokenizer.vocab_size, text_width=256, text_heads=8, text_layers=4)
model = train.CaptionUNet(config)
train.warm_start(model, parents[0])
model = model.cuda()
parallel = model  # one GPU, as in training
x = torch.randn(32, 3, 64, 64, device='cuda')
y = torch.tensor([train.tokens('A dog on a grassy field.', tokenizer, 96)] * 32, device='cuda')
with train.precision(torch.device('cuda')):
    loss = train.edm_loss(parallel, x, y)
train.finite(loss, 'preflight loss')
loss.backward()
train.finite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.), 'preflight gradients')
print(json.dumps(dict(phase='gpu_preflight_passed', loss=float(loss.detach()), gpus=torch.cuda.device_count(),
                      gpu_gib=round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2))), flush=True)
# Fewer malloc arenas keep host memory from creeping up over a long run.
os.environ['MALLOC_ARENA_MAX'] = '2'
del parallel, model, x, y, loss
torch.cuda.empty_cache()
subprocess.run([sys.executable, str(src / 'train.py'), '--parent', str(parents[0]),
                '--tokenizer', str(src / 'tokenizer.json')], check=True, cwd=src)
'''
    if resume_from:
        preflight_start = script.index('config = json.loads(parents[0]')
        script = script[:preflight_start] + '''from resume import resume_inputs
checkpoint, data = resume_inputs(Path('/kaggle/input'))
print(json.dumps(dict(phase='resume_inputs', checkpoint=str(checkpoint), data=str(data))), flush=True)
test_root = src / 'checks'
(test_root / 'tests').mkdir(parents=True, exist_ok=True)
(test_root / 'kelus').mkdir(exist_ok=True)
(test_root / 'kaggle/pixels_broad').mkdir(parents=True, exist_ok=True)
for name, relative in {'test_pixels_broad.py': 'tests/test_pixels_broad.py',
                       'train.py': 'kaggle/pixels_broad/train.py',
                       'kani_pixels_v3.py': 'kaggle/kani_pixels_v3.py',
                       'tokenizer.py': 'kelus/tokenizer.py'}.items():
    (test_root / relative).write_text(SOURCES[name])
subprocess.run([sys.executable, str(test_root / 'tests/test_pixels_broad.py')], check=True)
subprocess.run([sys.executable, str(src / 'train.py'), '--parent', str(parents[0]),
                '--tokenizer', str(src / 'tokenizer.json'), '--resume', str(checkpoint),
                '--data', str(data)], check=True, cwd=src)
'''
        if recovery_files:
            script = script.replace("from resume import resume_inputs\ncheckpoint, data = resume_inputs(Path('/kaggle/input'))",
                                    "from resume import fetch_resume_outputs\ncheckpoint, data = fetch_resume_outputs(" +
                                    repr(recovery_files) + ", Path('/kaggle/working/broad-data'), Path('/tmp/broad-resume/checkpoint.pt'))")
    out = output or here / ('resume_kernel' if resume_from else 'kernel')
    out.mkdir(exist_ok=True)
    (out / 'kernel.py').write_text(script.replace('__SOURCES__', repr(sources)))
    metadata = dict(id='keluscorp/kani-pixels-broad-v3', title='Kani Pixels Broad v3',
                    code_file='kernel.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=['keluscorp/kani-pixels-v3-parent'],
                    kernel_sources=[resume_from] if resume_from and not recovery_files else [], competition_sources=[])
    if resume_from:
        metadata.update(id='keluscorp/kani-pixels-broad-resume-v3', title='Kani Pixels Broad Resume v3')
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-from')
    parser.add_argument('--recover-outputs', action='store_true',
                        help='Submit a private resume using temporary signed Kaggle output links when attachment is unavailable')
    args = parser.parse_args()
    if args.recover_outputs:
        if not args.resume_from or len(args.resume_from.split('/')) != 2:
            parser.error('--recover-outputs requires --resume-from OWNER/SLUG')
        from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest
        from resume import RECOVERY_FILES
        api = KaggleApi()
        api.authenticate()
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug = args.resume_from.split('/')
        request.page_size = 200
        with api.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            files = {item.file_name: item.url for item in response.files if item.file_name in RECOVERY_FILES}
        if set(files) != set(RECOVERY_FILES):
            raise RuntimeError('Previous Kaggle output is missing required recovery files')
        with tempfile.TemporaryDirectory(prefix='kani-broad-submit-') as temporary:
            out = build(args.resume_from, Path(temporary), files)
            subprocess.run(['kaggle', 'kernels', 'push', '-p', str(out), '--accelerator', 'NvidiaTeslaT4'], check=True)
    else:
        print(build(resume_from=args.resume_from))
