"""Kani Pixels Broad v4 on Modal: pixels_tpu.py (pure JAX) on one H100 instead of a Kaggle TPU.

Budget: Modal's free Starter plan gives $30 of compute a month. An H100 is $3.95 an hour, plus about $1.30 for the
16 CPU cores and 64 GiB beside it (they decode the pictures), so a 5-hour session is about $26. Nothing here
spends past that on its own; check `modal billing summary` before starting another session.

Everything lives in the Modal volume "kani-pixels":

    /weights/                  kani-otter-4-13.npz (= checkpoints/kani-otter-4-13-release.npz), kani-pixels-v3.npz + .json
    /aspectus-data/<part>/     picture parts copied from the Kani Aspectus data kernels on Kaggle (index.jsonl + shards)
    /run/pixels-broad-v4/      checkpoint.npz, progress.json, metrics.jsonl, samples-*.png, status.json, the model

The pictures come from Kaggle through short-lived signed links that this computer asks Kaggle for (with the
hashtagpro credentials kept on this Mac); no Kaggle token is ever sent to Modal.

Once:
    modal deploy kaggle/pixels_broad/modal_pixels.py
    modal volume put kani-pixels checkpoints/kani-otter-4-13-release.npz /weights/kani-otter-4-13.npz
    modal volume put kani-pixels checkpoints/kani-pixels-v3/kani-pixels-v3.npz /weights/kani-pixels-v3.npz
    modal volume put kani-pixels checkpoints/kani-pixels-v3/kani-pixels-v3.json /weights/kani-pixels-v3.json
    KAGGLE_API_TOKEN=... python3 kaggle/pixels_broad/kaggle_links.py > /tmp/links.json   # a Python with the kaggle package
    python kaggle/pixels_broad/modal_pixels.py fetch --links /tmp/links.json            # copy the picture parts (CPU, cents)

Sessions (run on Modal's side; this computer can sleep):
    python kaggle/pixels_broad/modal_pixels.py start --hours 5
    python kaggle/pixels_broad/modal_pixels.py status
    modal volume get kani-pixels /run/pixels-broad-v4/samples-final.png .
"""
import json
from pathlib import Path
import subprocess

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # inside a container this file sits in /root
VOLUME = Path('/vol')
RUN = VOLUME / 'run' / 'pixels-broad-v4'
# Kaggle kernel -> the picture parts copied from its output (DiffusionDB is not used for drawing)
PARTS = {  # also in kaggle_links.py
    'hashtagpro/kani-aspectus-data': ('coco', 'docci'),
    'hashtagpro/kani-aspectus-megalith1': ('megalith1',),
    'hashtagpro/kani-aspectus-megalith2': ('megalith2',),
    'hashtagpro/kani-aspectus-pd12m2': ('pd12m2',),
}

app = modal.App('kani-pixels')
volume = modal.Volume.from_name('kani-pixels', create_if_missing=True)
image = modal.Image.debian_slim(python_version='3.12').pip_install('jax[cuda12]==0.7.2', 'numpy==2.3.3', 'pillow==11.3.0')
if modal.is_local():
    image = (image.add_local_file(HERE / 'pixels_tpu.py', '/app/pixels_tpu.py')
             .add_local_file(ROOT / 'kaggle' / 'aspectus' / 'aspectus_tpu.py', '/app/aspectus_tpu.py')
             .add_local_file(ROOT / 'kelus' / 'tokenizer.py', '/app/tokenizer.py'))
fetch_image = modal.Image.debian_slim(python_version='3.12')


@app.function(image=fetch_image, volumes={str(VOLUME): volume}, cpu=4, memory=8192, timeout=3 * 3600)
def copy_parts(links: dict):
    """links {relative path under aspectus-data: signed URL} -> the volume. Files already there in full are kept."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    import urllib.request

    def get(item):
        relative, url = item
        target = VOLUME / relative
        if target.exists():
            return relative, target.stat().st_size, 'kept'
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + '.part')
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as response, open(temp, 'wb') as f:
                    expected = int(response.headers.get('Content-Length') or -1)
                    while chunk := response.read(1 << 22):
                        f.write(chunk)
                if expected >= 0 and temp.stat().st_size != expected:
                    raise OSError(f'short download {temp.stat().st_size} of {expected}')
                temp.replace(target)
                return relative, target.stat().st_size, 'copied'
            except Exception as error:  # noqa: BLE001  (retried, then reported)
                if attempt == 3:
                    return relative, 0, f'failed: {error}'
                time.sleep(5 * (attempt + 1))

    began, results = time.time(), []
    with ThreadPoolExecutor(16) as pool:
        for relative, size, how in pool.map(get, sorted(links.items())):
            results.append((relative, size, how))
            if how.startswith('failed'):
                print(relative, how, flush=True)
    volume.commit()
    failed = [r for r in results if r[2].startswith('failed')]
    total = sum(r[1] for r in results)
    return {'files': len(results), 'failed': [r[0] for r in failed], 'gigabytes': round(total / 1e9, 2),
            'minutes': round((time.time() - began) / 60, 1)}


@app.function(image=image, volumes={str(VOLUME): volume}, gpu='H100', cpu=16, memory=65536, timeout=7 * 3600)
def train(hours: float, batch: int):
    """One session: continues from /run/pixels-broad-v4/checkpoint.npz when it is there."""
    try:
        subprocess.run(['python', '-u', '/app/pixels_tpu.py', 'train', '--input', str(VOLUME), '--folder', str(RUN),
                        '--otter', str(VOLUME / 'weights' / 'kani-otter-4-13.npz'),
                        '--parent', str(VOLUME / 'weights' / 'kani-pixels-v3.npz'),
                        '--hours', str(hours), '--plan-hours', str(hours), '--batch', str(batch),
                        '--workers', '14', '--require-tpu', '0', '--work', '/tmp/pixels-work'], check=True, cwd='/app')
    finally:
        volume.commit()


@app.function(image=fetch_image, volumes={str(VOLUME): volume})
def report():
    volume.reload()
    lines = []
    for name in ('status.json', 'progress.json'):
        path = RUN / name
        lines.append(f'== {name}\n' + (path.read_text() if path.exists() else '(not yet)'))
    metrics = RUN / 'metrics.jsonl'
    if metrics.exists():
        rows = metrics.read_text().splitlines()
        lines.append('== metrics.jsonl (validation rows + last 3)\n' + '\n'.join(
            [r for r in rows if '"validation"' in r] + rows[-3:]))
    pictures = sorted(p.name for p in RUN.glob('samples-*.png')) if RUN.exists() else []
    lines.append('== sample grids: ' + ', '.join(pictures))
    parts = sorted(str(p.parent.relative_to(VOLUME)) for p in VOLUME.glob('aspectus-data/*/index.jsonl'))
    lines.append('== picture parts: ' + ', '.join(parts))
    return '\n'.join(lines)


def cli():
    import argparse
    parser = argparse.ArgumentParser(description='Kani Pixels Broad v4 on the deployed Modal app.')
    parser.add_argument('command', choices=['fetch', 'start', 'status'])
    parser.add_argument('--hours', type=float, default=5.0, help='training time; 5 hours on an H100 is about $26 of the $30 a month')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--links', help='fetch: JSON from kaggle_links.py (deleted after use)')
    args = parser.parse_args()
    if args.command == 'status':
        print(modal.Function.from_name(app.name, 'report').remote())
    elif args.command == 'fetch':
        if not args.links:
            raise SystemExit('First: python3 kaggle/pixels_broad/kaggle_links.py > links.json (a Python with the kaggle package)')
        path = Path(args.links)
        links = json.loads(path.read_text())
        path.unlink()  # signed links: short-lived, but not kept around
        print(f'{len(links)} files; copying on Modal...', flush=True)
        print(json.dumps(modal.Function.from_name(app.name, 'copy_parts').remote(links), indent=1))
    else:
        if not 0.25 <= args.hours <= 6:
            raise SystemExit('Use --hours between 0.25 and 6 (6 hours on an H100 already uses the whole free month).')
        call = modal.Function.from_name(app.name, 'train').spawn(args.hours, args.batch)
        print(f'Started a {args.hours}-hour session (call {call.object_id}); follow it at modal.com/apps. '
              'Check: python kaggle/pixels_broad/modal_pixels.py status')


if __name__ == '__main__':
    cli()
