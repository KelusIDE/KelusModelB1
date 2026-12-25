"""Grow a prepared Bora corpus's training split; validation and test clips stay byte-identical.

The parent's rows (all splits, same order) and clips are copied first. New training clips come from the same
pinned manifests and the same per-cluster shuffle as data.plan, so the larger pick is a superset of the parent's.
Every new clip is decoded, screened and deduplicated against all parent clips (held-out ones included).
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import time

import numpy as np
import requests

from data import CLUSTERS, REPO, REVISION, decode, fetch, plan, visual_stats


def heldout_digest(rows):
    """Identity of the validation/test clips, independent of row order and of the training split."""
    keys = sorted(f"{r['split']}:{r['image_hash']}" for r in rows if r['split'] != 'train')
    return hashlib.sha256('\n'.join(keys).encode()).hexdigest()


def manifest_rows():
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/clips_256_manifests?limit=1000', timeout=60)
    response.raise_for_status()
    parts = sorted(x['path'] for x in response.json()
                   if PurePosixPath(x['path']).name.startswith('part_') and x['path'].endswith('.csv'))
    if not parts:
        raise RuntimeError('No verified standardized manifests')
    with ThreadPoolExecutor(6) as pool:
        return [r for batch in pool.map(lambda part: list(csv.DictReader(io.StringIO(fetch(part).decode('utf-8-sig')))), parts)
                for r in batch]


def new_train_rows(rows, parent_rows, train, held):
    """Training rows the bigger plan adds; checks the plan reproduces the parent's held-out picks."""
    chosen = plan(rows, train, held, fill=True)
    planned_held = {(r['split'], r['std_path']) for r in chosen if r['split'] != 'train'}
    parent_held = {(r['split'], r['std_path']) for r in parent_rows if r['split'] != 'train'}
    if not parent_held <= planned_held:
        raise RuntimeError('The pinned plan no longer reproduces the parent validation/test picks')
    parent_paths = {r['std_path'] for r in parent_rows}
    return [r for r in chosen if r['split'] == 'train' and r['std_path'] not in parent_paths]


def grow(parent, out, train=1500, held=24, hours=4., threads=6, rows=None):
    parent, out = Path(parent), Path(out)
    started = time.monotonic()
    parent_manifest = json.loads((parent / 'manifest.json').read_text())
    parent_index = (parent / 'index.jsonl').read_bytes()
    if hashlib.sha256(parent_index).hexdigest() != parent_manifest['index_sha256']:
        raise RuntimeError('Parent index does not match its manifest')
    parent_rows = [json.loads(line) for line in parent_index.decode().splitlines()]
    (out / 'clips').mkdir(parents=True, exist_ok=True)
    for row in parent_rows:
        shutil.copyfile(parent / row['file'], out / row['file'])
    for name in ('dataset-card.md', 'standardization.md'):
        if (parent / name).exists():
            shutil.copyfile(parent / name, out / name)
    jobs = new_train_rows(manifest_rows() if rows is None else rows, parent_rows, train, held)
    print(json.dumps(dict(phase='grow_plan', parent_rows=len(parent_rows), new_candidates=len(jobs),
                          per_cluster=dict(Counter(r['cluster'] for r in jobs)))), flush=True)
    hashes = {r['image_hash'] for r in parent_rows}
    kept, rejected = [], Counter()

    def process(row):
        if time.monotonic() - started > hours * 3600:
            return row, None, None, 'prepare_time_limit'
        try:
            blob = fetch(row['std_path'], limit=8_000_000)
            if len(blob) != int(row['std_bytes']):
                raise ValueError('Manifest byte count does not match video')
            with tempfile.NamedTemporaryFile(suffix='.mp4') as temp:
                temp.write(blob); temp.flush()
                pixels = decode(temp.name)
            stats = visual_stats(pixels)
            if stats['pixel_std'] < 2 or stats['max_jump'] > .40:
                return row, None, None, 'blank_or_hard_cut'
            return row, pixels, stats, None
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            return row, None, None, type(error).__name__

    with ThreadPoolExecutor(threads) as pool:
        for i, (row, pixels, stats, error) in enumerate(pool.map(process, jobs), 1):
            if error:
                rejected[error] += 1
            else:
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                if digest in hashes:
                    rejected['duplicate_decoded_clip'] += 1
                else:
                    hashes.add(digest)
                    np.save(out / 'clips' / (digest + '.npy'), pixels, allow_pickle=False)
                    kept.append(dict(row, image_hash=digest, file='clips/' + digest + '.npy', **stats))
            if i % 250 == 0:
                print(json.dumps(dict(phase='grow', processed=i, total=len(jobs), accepted=len(kept),
                                      rejected=dict(rejected), minutes=round((time.monotonic() - started) / 60, 1))), flush=True)
    all_rows = parent_rows + kept
    coverage = Counter((r['cluster'], r['split']) for r in all_rows)
    parent_coverage = Counter((r['cluster'], r['split']) for r in parent_rows)
    for key, count in parent_coverage.items():
        if coverage[key] < count:
            raise RuntimeError(f'Coverage shrank for {key}')
    index = ''.join(json.dumps(row) + '\n' for row in all_rows)
    (out / 'index.jsonl').write_text(index)
    manifest = dict(parent_manifest, splits=dict(Counter(r['split'] for r in all_rows)),
                    coverage={c: {s: coverage[c, s] for s in ['train', 'validation', 'test']} for c in CLUSTERS},
                    rejected=dict(rejected), index_sha256=hashlib.sha256(index.encode()).hexdigest(),
                    parent_index_sha256=parent_manifest['index_sha256'], parent_heldout_sha256=heldout_digest(parent_rows),
                    heldout_sha256=heldout_digest(all_rows), train_cap_per_cluster=train,
                    growth=dict(parent_train=sum(r['split'] == 'train' for r in parent_rows), added_train=len(kept)))
    if manifest['heldout_sha256'] != manifest['parent_heldout_sha256']:
        raise RuntimeError('Validation/test clips changed while growing')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(phase='grown_data_ready', **{k: manifest[k] for k in
                          ('splits', 'coverage', 'rejected', 'index_sha256', 'parent_index_sha256', 'growth')})), flush=True)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--parent', required=True); p.add_argument('--out', required=True)
    p.add_argument('--train', type=int, default=1500); p.add_argument('--hours', type=float, default=4.)
    a = p.parse_args(); grow(a.parent, a.out, a.train, hours=a.hours)
