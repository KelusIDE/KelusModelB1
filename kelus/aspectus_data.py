"""Kani Aspectus 1 data: Open Images pictures with people's spoken descriptions (Localized Narratives).

Pillow opens every downloaded picture, turns it the right way up, shrinks it to SIZE x SIZE (the whole picture,
squeezed, so nothing a description mentions is cropped away) and stores it as a small JPEG inside a shard file.
The originals are never kept. Labels are Open Images' human-verified image-level labels.

    .venv/bin/python -m kelus.aspectus_data lists            # caption, rotation and label lists (streamed)
    .venv/bin/python -m kelus.aspectus_data fetch --split validation --limit 4000
    .venv/bin/python -m kelus.aspectus_data fetch --split train
    .venv/bin/python -m kelus.aspectus_data fetch --split test --limit 4000   # final test only; never trained on
    .venv/bin/python -m kelus.aspectus_data status

Sources: Localized Narratives (Pont-Tuset et al. 2020, CC BY 4.0) and Open Images V7 (labels CC BY 4.0, pictures
listed as CC BY 2.0 by their Flickr authors).
"""
import argparse
import csv
import http.client
import io
import json
import os
from pathlib import Path
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request

from PIL import Image

try:  # python.org Python ships without root certificates; certifi has them. Verification stays on.
    import certifi
    TLS = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    TLS = ssl.create_default_context()

ROOT = Path('data/aspectus')
SIZE = 160
QUALITY = 90
SHARD_BYTES = 256 * 2 ** 20
USER_AGENT = 'kani-aspectus'
NARRATIVES = 'https://storage.googleapis.com/localized-narratives/annotations/'
OPEN_IMAGES = 'https://storage.googleapis.com/openimages/'
SPLITS = {
    'train': {'captions': 'open_images_train_v6_captions.jsonl', 'rotation': '2018_04/train/train-images-boxable-with-rotation.csv',
              'labels': 'v7/oidv7-train-annotations-human-imagelabels.csv', 'folder': 'train'},
    'validation': {'captions': 'open_images_validation_captions.jsonl', 'rotation': '2018_04/validation/validation-images-with-rotation.csv',
                   'labels': 'v7/oidv7-val-annotations-human-imagelabels.csv', 'folder': 'validation'},
    'test': {'captions': 'open_images_test_captions.jsonl', 'rotation': '2018_04/test/test-images-with-rotation.csv',
             'labels': 'v7/oidv7-test-annotations-human-imagelabels.csv', 'folder': 'test'},
}


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    temp = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=60, context=TLS) as response, open(temp, 'wb') as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    temp.replace(path)
    return path


def stream_csv(url):
    """Rows of a big remote CSV without saving it (the train label list is 2.7 GB)."""
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    response = urllib.request.urlopen(request, timeout=120, context=TLS)
    yield from csv.DictReader(io.TextIOWrapper(response, encoding='utf-8', newline=''))


def lists(split):
    """data/aspectus/lists/<split>.jsonl: one row per picture with every description, its rotation and labels."""
    spec, folder = SPLITS[split], ROOT / 'lists'
    out = folder / f'{split}.jsonl'
    if out.exists():
        print(f'{out} already made')
        return
    captions = {}
    for line in open(download(NARRATIVES + spec['captions'], folder / spec['captions']), encoding='utf-8'):
        row = json.loads(line)
        text = ' '.join(row['caption'].split())
        if text:
            captions.setdefault(row['image_id'], []).append(text)
    print(f'{split}: {len(captions):,} pictures with descriptions', flush=True)
    rotation, licenses = {}, {}
    for row in stream_csv(OPEN_IMAGES + spec['rotation']):
        if row['ImageID'] in captions:
            rotation[row['ImageID']] = int(float(row['Rotation'] or 0))
            licenses[row['ImageID']] = row.get('License', '')
    print(f'{split}: rotation known for {len(rotation):,}', flush=True)
    labels, seen = {}, 0
    for row in stream_csv(OPEN_IMAGES + spec['labels']):
        seen += 1
        if row['ImageID'] in captions and row['Confidence'] == '1':
            labels.setdefault(row['ImageID'], []).append(row['LabelName'])
        if seen % 20_000_000 == 0:
            print(f'  {seen / 1e6:.0f}M label rows read', flush=True)
    temp = out.with_suffix('.part')
    with open(temp, 'w', encoding='utf-8') as f:
        for image_id, texts in captions.items():
            if image_id not in rotation:
                continue  # no rotation listed: we cannot be sure which way is up
            f.write(json.dumps({'id': image_id, 'captions': texts, 'rotation': rotation[image_id],
                                'license': licenses[image_id], 'labels': sorted(set(labels.get(image_id, [])))}) + '\n')
    temp.replace(out)
    print(f'{split}: wrote {out} ({sum(1 for _ in open(out)):,} pictures, {sum(1 for k in captions if k in labels):,} with labels)', flush=True)


def shrink(data, rotation):
    """Pillow: decode, turn upright (Open Images lists the angle counter-clockwise), squeeze to SIZE x SIZE, re-encode."""
    image = Image.open(io.BytesIO(data))
    image.draft('RGB', (SIZE * 2, SIZE * 2))  # let the JPEG decoder skip detail we would throw away
    image = image.convert('RGB')
    if rotation:
        image = image.rotate(rotation, expand=True)
    width, height = image.size
    image = image.resize((SIZE, SIZE), Image.Resampling.BICUBIC, reducing_gap=3.0)
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=QUALITY, optimize=True)
    return out.getvalue(), (width, height)


_local = threading.local()


def get(folder, image_id):
    for attempt in range(4):
        try:
            if getattr(_local, 'connection', None) is None:
                _local.connection = http.client.HTTPSConnection('s3.amazonaws.com', timeout=60, context=TLS)
            _local.connection.request('GET', f'/open-images-dataset/{folder}/{image_id}.jpg', headers={'User-Agent': USER_AGENT})
            response = _local.connection.getresponse()
            data = response.read()
            if response.status == 200:
                return data
            if response.status in (403, 404):
                return None
        except (OSError, http.client.HTTPException):
            _local.connection = None
        time.sleep(1 + attempt * 2)
    return None


def work(job):
    folder, row = job
    data = get(folder, row['id'])
    if data is None:
        return row, None, 'missing'
    try:
        small, original = shrink(data, row['rotation'])
    except Exception as error:  # a damaged download: skip the picture, keep going
        return row, None, f'unreadable: {type(error).__name__}'
    return row, small, original


class Shards:
    """Append-only shard files plus an index (one JSON line per stored picture) so an interrupted fetch resumes."""

    def __init__(self, split):
        self.folder = ROOT / 'images' / split
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / 'index.jsonl'
        self.done = set()
        self.number, self.handle = 0, None
        if self.index_path.exists():
            good = []
            for line in open(self.index_path, encoding='utf-8'):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # a half-written last line from a stop
                good.append(row)
            sizes = {}
            for row in good:
                sizes[row['shard']] = max(sizes.get(row['shard'], 0), row['offset'] + row['length'])
            good = [row for row in good if (self.folder / row['shard']).exists() and (self.folder / row['shard']).stat().st_size >= sizes[row['shard']]]
            self.index_path.write_text(''.join(json.dumps(row) + '\n' for row in good), encoding='utf-8')
            self.done = {row['id'] for row in good}
            self.number = len(sizes)
            for name, end in sizes.items():  # drop bytes written after the last indexed picture
                path = self.folder / name
                if path.stat().st_size > end:
                    with open(path, 'r+b') as f:
                        f.truncate(end)
        self.index = open(self.index_path, 'a', encoding='utf-8')
        self.open_next()

    def open_next(self):
        if self.handle:
            self.handle.close()
        self.name = f'shard-{self.number:04d}.bin'
        self.number += 1
        self.handle = open(self.folder / self.name, 'ab')

    def add(self, row, data, original):
        if self.handle.tell() + len(data) > SHARD_BYTES:
            self.open_next()
        offset = self.handle.tell()
        self.handle.write(data)
        self.index.write(json.dumps({'id': row['id'], 'shard': self.name, 'offset': offset, 'length': len(data),
                                     'original': list(original)}) + '\n')
        self.done.add(row['id'])

    def flush(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.index.flush()
        os.fsync(self.index.fileno())

    def close(self):
        self.flush()
        self.handle.close()
        self.index.close()


def fetch(split, limit=None, threads=48):
    rows = [json.loads(line) for line in open(ROOT / 'lists' / f'{split}.jsonl', encoding='utf-8')]
    rows.sort(key=lambda row: row['id'])  # Open Images ids are random hex, so this order is a fixed random sample
    if limit:
        rows = rows[:limit]
    shards = Shards(split)
    todo = [row for row in rows if row['id'] not in shards.done]
    print(f'{split}: {len(shards.done):,} stored, {len(todo):,} to fetch with {threads} threads', flush=True)
    started, stored, failed, megabytes = time.time(), 0, {}, 0.0
    folder = SPLITS[split]['folder']
    with ThreadPoolExecutor(threads) as pool:
        for count, (row, data, note) in enumerate(pool.map(work, ((folder, row) for row in todo)), 1):
            if data is None:
                failed[note] = failed.get(note, 0) + 1
            else:
                shards.add(row, data, note)
                stored += 1
                megabytes += len(data) / 2 ** 20
            if count % 2000 == 0 or count == len(todo):
                shards.flush()
                rate = count / (time.time() - started)
                print(json.dumps({'split': split, 'done': count, 'of': len(todo), 'stored': stored, 'failed': failed,
                                  'pictures_per_second': round(rate, 1), 'stored_mb': round(megabytes),
                                  'hours_left': round((len(todo) - count) / max(rate, 1e-9) / 3600, 2)}), flush=True)
    shards.close()


def status():
    for split in SPLITS:
        path = ROOT / 'images' / split / 'index.jsonl'
        listed = ROOT / 'lists' / f'{split}.jsonl'
        stored = sum(1 for _ in open(path)) if path.exists() else 0
        total = sum(1 for _ in open(listed)) if listed.exists() else 0
        size = sum(p.stat().st_size for p in (ROOT / 'images' / split).glob('shard-*.bin')) if path.exists() else 0
        print(f'{split}: {stored:,} of {total:,} pictures stored, {size / 2 ** 30:.2f} GB')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['lists', 'fetch', 'status'])
    parser.add_argument('--split', choices=list(SPLITS), action='append')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--threads', type=int, default=48)
    args = parser.parse_args()
    if args.command == 'lists':
        for split in args.split or ['validation', 'test', 'train']:
            lists(split)
    elif args.command == 'fetch':
        for split in args.split or ['train']:
            fetch(split, args.limit, args.threads)
    else:
        status()


if __name__ == '__main__':
    main()
