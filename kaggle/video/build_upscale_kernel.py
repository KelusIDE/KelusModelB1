"""Package the Bora video upscaler (upscale_train.py) as a private Kaggle GPU script for the hashtagpro account.

    python build_upscale_kernel.py [--hours 7.5] [--slug kani-video-bora-upscale-v1] [--resume-from KERNEL | --resume-dataset DATASET]
    cd ~ && KAGGLE_API_TOKEN=... kaggle kernels push -p .../kaggle/video/upscale_kernel --accelerator NvidiaTeslaT4

Kaggle derives the slug from the title, so the two must agree (title = slug words capitalised).
"""
import argparse
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMPLATE = r'''import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

started = time.monotonic()
src = Path('/kaggle/working/upscale-src'); src.mkdir(exist_ok=True)
FILES = __FILES__
for name, value in FILES.items():
    (src / name).write_text(value)
missing = [package for module, package in [('PIL', 'pillow'), ('requests', 'requests'), ('safetensors', 'safetensors')]
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
if not shutil.which('ffmpeg'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'imageio-ffmpeg'], check=True)
    import imageio_ffmpeg
    (src / 'ffmpeg').symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ['PATH'] = str(src) + os.pathsep + os.environ['PATH']
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('MALLOC_ARENA_MAX', '2')  # fewer glibc heaps for DataParallel's threads (training runs as a subprocess)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Kaggle GPU required')
print(json.dumps(dict(phase='machine', gpus=torch.cuda.device_count(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__)), flush=True)

# Fast tests, then a one-minute synthetic run on the GPUs (two-GPU split, float16) before spending hours.
subprocess.run([sys.executable, '-m', 'unittest', 'test_upscale.Split', 'test_upscale.Network'], cwd=src, check=True)
subprocess.run([sys.executable, 'upscale_train.py', '--fake', '--tiny', '--out', '/kaggle/working/smoke', '--minutes', '1',
                '--train-per-cluster', '4', '--val-per-cluster', '2', '--batch', '4', '--frames', '4', '--crop', '64',
                '--eval-every', '20', '--sample-steps', '3'], cwd=src, check=True)
shutil.rmtree('/kaggle/working/smoke')

out = Path('/kaggle/working/upscale')
RESUME = __RESUME__
command = [sys.executable, 'upscale_train.py', '--out', str(out), '--hours', str(__HOURS__)]
if RESUME:
    found = sorted(Path('/kaggle/input').rglob('checkpoint.pt'))
    if len(found) != 1:
        raise RuntimeError(f'Expected one checkpoint.pt in the attached kernel, found {len(found)}')
    command += ['--resume', str(found[0])]
code = subprocess.run(command, cwd=src).returncode
print(json.dumps(dict(phase='kernel', exit_code=code, hours=round((time.monotonic() - started) / 3600, 2))), flush=True)
shutil.rmtree(src, ignore_errors=True)
if code:
    raise SystemExit(code)
'''


def title_for(slug):
    return ' '.join(w if w[:1] == 'v' and w[1:].isdigit() else w.capitalize() for w in slug.split('-'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hours', type=float, default=7.5)
    p.add_argument('--slug', default='kani-video-bora-upscale-v1')
    p.add_argument('--resume-from', help='owner/slug of an earlier upscale kernel whose checkpoint.pt continues')
    p.add_argument('--resume-dataset', help='owner/slug of a dataset holding checkpoint.pt (Kaggle does not attach errored kernels)')
    a = p.parse_args()
    files = {name: (HERE / name).read_text() for name in ['data.py', 'grow_data.py', 'upscale_train.py', 'test_upscale.py']}
    files['APACHE-2.0.txt'] = (ROOT / 'LICENSE').read_text()
    source = (TEMPLATE.replace('__FILES__', repr(files)).replace('__HOURS__', repr(float(a.hours)))
              .replace('__RESUME__', repr(bool(a.resume_from or a.resume_dataset))))
    ast.parse(source)
    out = HERE / 'upscale_kernel'
    out.mkdir(exist_ok=True)
    (out / 'kernel.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(
        id='hashtagpro/' + a.slug, title=title_for(a.slug), code_file='kernel.py', language='python', kernel_type='script',
        is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
        dataset_sources=[a.resume_dataset] if a.resume_dataset else [],
        kernel_sources=[a.resume_from] if a.resume_from else [], competition_sources=[]), indent=2) + '\n')
    print(f'Built {out}: {len(source):,} bytes, title {title_for(a.slug)!r}')


if __name__ == '__main__':
    main()
