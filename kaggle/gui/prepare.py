"""Prepare only selected licensed desktop screenshots on Kaggle, one shard at a time."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import random
import time
import zipfile

from PIL import Image
import pyarrow.parquet as pq
import requests

from actions import compact, parse_pyautogui, point, split_for
from data import Writer

SOURCES = {
    'clicks': dict(repo='mlfoundations-cua-dev/agentnet-clicks', revision='97d22ca7ee3cdbf19230f3502bfa67939d858e5b', license='MIT (original AgentNet)'),
    'actions': dict(repo='mlfoundations-cua-dev/agentnet-gimp-trajectories', revision='c2fa0950bb907ae13fdce28941903ab19611701b', license='MIT (original AgentNet)'),
    'benchmark': dict(repo='OS-Copilot/ScreenSpot-v2', revision='5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c', license='Apache-2.0'),
}


def download(source, filename, destination):
    url = f'https://huggingface.co/datasets/{source["repo"]}/resolve/{source["revision"]}/{filename}'
    destination = Path(destination)
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with destination.with_suffix('.part').open('wb') as file:
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
            destination.with_suffix('.part').replace(destination)
            return destination
        except requests.RequestException:
            destination.with_suffix('.part').unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f'Download failed: {source["repo"]}/{filename}') from None
            time.sleep(min(30, 2 ** attempt))


def shards(source):
    response = requests.get(f'https://huggingface.co/api/datasets/{source["repo"]}/tree/{source["revision"]}/data?limit=1000', timeout=60)
    response.raise_for_status()
    return sorted(x['path'] for x in response.json() if x['path'].endswith('.parquet'))


def screenshot(record):
    if not isinstance(record, dict) or not record.get('bytes'):
        raise ValueError('Screenshot bytes are required; local paths are not read')
    image = Image.open(io.BytesIO(record['bytes']))
    image.load()
    return image.convert('RGB')


def clicks(writer, row):
    if len(row['images']) != 1:
        raise ValueError('Grounding requires exactly one current screenshot')
    image = screenshot(row['images'][0])
    w, h = image.size
    if (row['image_width'], row['image_height']) != image.size:
        raise ValueError('Point coordinate dimensions do not match the screenshot')
    x, y = row['click_point']
    action = dict(action='click', point=point([x / w, y / h]))
    instruction = row['action_text'].strip()
    task = 'agentnet:' + row['task_id']
    writer.add(image, instruction, action, task, split_for(task), 'agentnet-clicks')


def trajectory(writer, row, rejected):
    images, raw = row['images'], row['raw_actions']
    if len(images) != len(raw) or len(raw) != row['num_steps']:
        raise ValueError('Action/screenshot alignment is ambiguous')
    task, history = 'agentnet:' + row['task_id'], []
    for frame, code in zip(images, raw):
        try:
            action = parse_pyautogui(code)
        except (ValueError, TypeError, SyntaxError, KeyError, IndexError):
            rejected['unsupported_action'] += 1
            # Keep the actual past label as context, not a fabricated replacement action.
            history.append(code[:240])
            continue
        image = screenshot(frame)
        writer.add(image, row['instruction'], action, task, split_for(task), 'agentnet-gimp', history[-3:])
        history.append(compact(action))


def benchmark(writer, scratch):
    source = SOURCES['benchmark']
    labels = download(source, 'screenspot_desktop_v2.json', scratch / 'benchmark.json')
    archive = download(source, 'screenspotv2_image.zip', scratch / 'benchmark.zip')
    rows = json.loads(labels.read_text())
    with zipfile.ZipFile(archive) as zipped:
        names = {}
        required = {r['img_filename'] for r in rows}
        for name in zipped.namelist():
            base = Path(name).name
            if base not in required or name.endswith('/'):
                continue
            if base in names:
                raise ValueError('Ambiguous benchmark screenshot names')
            names[base] = name
        for row in rows:
            image = Image.open(io.BytesIO(zipped.read(names[row['img_filename']]))).convert('RGB')
            w, h = image.size
            x, y, bw, bh = row['bbox']  # ScreenSpot-v2 stores pixel x,y,width,height.
            bbox = [x / w, y / h, (x + bw) / w, (y + bh) / h]
            action = dict(action='click', point=point([(x + bw / 2) / w, (y + bh / 2) / h]))
            writer.add(image, row['instruction'], action, row['img_filename'], 'benchmark', 'screenspot-v2', bbox=bbox)
    archive.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--size', type=int, default=448)
    parser.add_argument('--click-shards', type=int, default=16)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    scratch = a.out / 'scratch'
    scratch.mkdir(exist_ok=True)
    writer, rejected = Writer(a.out, a.size), Counter()
    for source_name in ('clicks', 'actions'):
        source = SOURCES[source_name]
        files = shards(source)
        random.Random(811).shuffle(files)
        files = files[:a.click_shards] if source_name == 'clicks' else files
        for filename in files:
            before = len(writer.rows)
            shard = download(source, filename, scratch / 'shard.parquet')
            # Small batches bound Arrow host memory even for multi-image trajectories.
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
                row = batch.to_pylist()[0]
                try:
                    if source_name == 'clicks':
                        clicks(writer, row)
                    else:
                        trajectory(writer, row, rejected)
                except (ValueError, TypeError, KeyError, OSError):
                    rejected['invalid_' + source_name] += 1
            shard.unlink()
            if len(writer.rows) == before:
                raise RuntimeError(f'No usable records from {source_name}/{filename}; refusing to continue with a schema mismatch')
            print(json.dumps(dict(phase='prepare', source=source_name, shard=filename, rows=len(writer.rows), rejected=dict(rejected))), flush=True)
    benchmark(writer, scratch)
    rows = writer.finish()
    counts = Counter(r['split'] for r in rows)
    if any(counts[split] < 50 for split in ('train', 'validation', 'test', 'benchmark')):
        raise RuntimeError(f'Insufficient disjoint evaluation data: {dict(counts)}')
    source_counts = Counter(r['source'] for r in rows)
    action_counts = Counter(r['action']['action'] for r in rows if r['split'] == 'train')
    if source_counts['agentnet-clicks'] < 1000 or source_counts['agentnet-gimp'] < 200 or action_counts['type'] < 20 or action_counts['drag'] < 10:
        raise RuntimeError(f'Insufficient usable real-screen/action supervision: {dict(source_counts)}, {dict(action_counts)}')
    manifest = dict(sources=SOURCES, splits=dict(counts), rejected=dict(rejected),
                    source_rows=dict(source_counts), actions=dict(action_counts),
                    size=a.size, click_shards=a.click_shards, original_weights='Kani Aspectus 2 only')
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (a.out / 'SOURCES.txt').write_text('AgentNet / OpenCUA, Xinyuan Wang et al., 2025, MIT: https://huggingface.co/datasets/xlangai/AgentNet\n'
                                    'Click and GIMP trajectory mirrors: https://huggingface.co/mlfoundations-cua-dev\n'
                                    'ScreenSpot-v2, OS-Copilot, Apache-2.0: https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2\n'
                                    'ScreenSpot is final evaluation only; it never enters training or checkpoint selection.\n')
    download(dict(repo='xlangai/AgentNet', revision='d76ee50a63fad81cfdbe576416757d7c2091ed50'),
             'LICENSE.txt', a.out / 'AGENTNET-LICENSE.txt')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
