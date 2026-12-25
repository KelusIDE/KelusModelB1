"""Pinned Bora RGB clips; source-video splits and bounded cloud-only preparation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import subprocess
import tempfile
import time
from urllib.parse import quote

import numpy as np
import requests
from torch.utils.data import Dataset
import torch

REPO = 'Ami1ne/Bora'
REVISION = '0dc571b9a014750663ffe20aa159e84223a98e8f'
GROUPS = {
    'fluid_liquid': 'fluid_simulation liquid_dynamics fluid_obstacles splashes_droplets water_surface_events submersion buoyancy waves_ocean_physics ink_dye_simulation',
    'optical_abstract': 'light_shadow_motion reflection_motion abstract_visuals particles microscopic camera_motion camera_observation surface_interaction complex_multi_object',
    'human_motion': 'human_interaction everyday_actions sports_fitness cooking eating_drinking hand_object_interaction crowd_motion',
    'granular_soft': 'sand_granular_motion cloth_simulation soft_body melting_freezing evaporation_condensation snow_ice_motion',
    'rigid_mechanical': 'rigid_body_physics destruction chain_reactions collision_events mechanical_motion assembly_disassembly opening_closing',
    'nature_weather_time': 'nature_weather landscapes natural_cycles growth_transformation timelapse',
    'fire_smoke': 'smoke_fire_particles fire_heat fire_spread smoke_dynamics',
    'space': 'nasa', 'animal_motion': 'animals animal_interactions',
    'vehicles_transport': 'vehicles vehicle_interactions',
    'urban_architecture': 'urban architecture', 'underwater': 'underwater',
}
CLUSTERS = sorted(GROUPS)
CATEGORY = {category: group for group, words in GROUPS.items() for category in words.split()}
LICENSES = {'pexels': 'Pexels License (free to use)', 'pixabay': 'Pixabay License (free to use)', 'nasa': 'Public Domain (NASA)'}


def fetch(path, limit=4_000_000):
    """Never fetch raw footage, external URLs or latent/pretrained model files."""
    parts = PurePosixPath(path).parts
    if not parts or '..' in parts or PurePosixPath(path).is_absolute():
        raise ValueError('Invalid dataset path')
    url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(path, safe="/")}'
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                chunks, size = [], 0
                for chunk in response.iter_content(65536):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError('Dataset file exceeds configured byte limit')
                    chunks.append(chunk)
                return b''.join(chunks)
        except requests.RequestException:
            if attempt == 3:
                raise RuntimeError(f'Cannot fetch Bora file {path}') from None
            time.sleep(2 ** attempt)


def source_key(row):
    # Same stock asset in different batches/categories must stay in one split.
    return row['source'] + ':' + row['source_file'].casefold()


def split_for(key):
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return 'test' if bucket < 10 else 'validation' if bucket < 20 else 'train'


def plan(rows, train=320, held=24, fill=False):
    """fill=True accepts fewer train clips than `train` when a cluster runs out (held-out caps stay strict).
    The greedy pick over a fixed shuffle makes a bigger cap a superset of a smaller one."""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        path = row['std_path']
        if path in seen:
            continue
        seen.add(path)
        if row['source'] not in LICENSES or row['license'] != LICENSES[row['source']]:
            raise ValueError('Unrecognized source/license; refusing to discard attribution')
        if row['category'] not in CATEGORY:
            raise ValueError('Unknown Bora category: ' + row['category'])
        if not path.startswith('clips_256/shard_') or not path.endswith('.mp4') or '..' in PurePosixPath(path).parts:
            raise ValueError('Unexpected standardized video path')
        if (int(row['std_frames']), int(row['std_width']), int(row['std_height']), float(row['std_fps'])) != (37, 256, 256, 8.):
            raise ValueError('Bora frame contract changed')
        row = dict(row, cluster=CATEGORY[row['category']], source_key=source_key(row))
        row['split'] = split_for(row['source_key'])
        groups[row['cluster'], row['split']].append(row)
    chosen = []
    for cluster in CLUSTERS:
        for split, cap in [('train', train), ('validation', held), ('test', held)]:
            candidates = groups[cluster, split]
            random.Random('bora-2026:' + cluster + split).shuffle(candidates)
            counts, selected = Counter(), []
            for row in candidates:
                if counts[row['source_key']] >= 2:
                    continue
                counts[row['source_key']] += 1
                selected.append(row)
                if len(selected) == cap:
                    break
            if len(selected) < cap and not (fill and split == 'train' and selected):
                raise ValueError(f'Insufficient source-diverse data for {cluster}/{split}: {len(selected)} < {cap}')
            chosen.extend(selected)
    return chosen


def decode(path, size=64, frames=37):
    result = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path), '-an',
                             '-vf', f'scale={size}:{size}:flags=area', '-frames:v', str(frames),
                             '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], capture_output=True, timeout=40)
    expected = frames * size * size * 3
    if result.returncode or len(result.stdout) != expected:
        raise ValueError(f'Video decode failed or has missing frames ({len(result.stdout)} / {expected} bytes)')
    return np.frombuffer(result.stdout, np.uint8).reshape(frames, size, size, 3).copy()


def visual_stats(pixels):
    diffs = np.abs(np.diff(pixels.astype(np.float32) / 255., axis=0)).mean((1, 2, 3))
    return dict(motion=float(diffs.mean()), max_jump=float(diffs.max()), pixel_std=float(pixels.std()))


def prepare(out, train=320, held=24, hours=1.5):
    out = Path(out)
    (out / 'clips').mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/clips_256_manifests?limit=1000', timeout=60)
    response.raise_for_status()
    parts = sorted(x['path'] for x in response.json() if PurePosixPath(x['path']).name.startswith('part_') and x['path'].endswith('.csv'))
    if not parts:
        raise RuntimeError('No verified standardized manifests')

    def read(part):
        return list(csv.DictReader(io.StringIO(fetch(part).decode('utf-8-sig'))))

    with ThreadPoolExecutor(6) as pool:
        rows = [r for batch in pool.map(read, parts) for r in batch]
    jobs = plan(rows, train, held)
    (out / 'dataset-card.md').write_bytes(fetch('README.md'))
    (out / 'standardization.md').write_bytes(fetch('clips_256_manifests/README.md'))
    print(json.dumps(dict(phase='data_plan', manifest_rows=len(rows), selected=len(jobs), clusters=CLUSTERS)), flush=True)
    hashes, kept, rejected = {}, [], Counter()

    def process(row):
        if time.monotonic() - started > hours * 3600:
            return row, None, 'prepare_time_limit'
        try:
            blob = fetch(row['std_path'], limit=8_000_000)
            if len(blob) != int(row['std_bytes']):
                raise ValueError('Manifest byte count does not match video')
            with tempfile.NamedTemporaryFile(suffix='.mp4') as temp:
                temp.write(blob); temp.flush()
                pixels = decode(temp.name)
            stats = visual_stats(pixels)
            if stats['pixel_std'] < 2 or stats['max_jump'] > .40:
                return row, None, 'blank_or_hard_cut'
            digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            np.save(out / 'clips' / (digest + '.npy'), pixels, allow_pickle=False)
            return dict(row, image_hash=digest, file='clips/' + digest + '.npy', **stats), digest, None
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            return row, None, type(error).__name__

    # Held-out records reserve exact duplicate clips before training records.
    jobs.sort(key=lambda r: {'test': 0, 'validation': 1, 'train': 2}[r['split']])
    with ThreadPoolExecutor(6) as pool:
        for i, (row, digest, error) in enumerate(pool.map(process, jobs), 1):
            if error:
                rejected[error] += 1
            elif digest in hashes:
                rejected['duplicate_decoded_clip'] += 1
            else:
                hashes[digest] = row['split']; kept.append(row)
            if i % 100 == 0:
                print(json.dumps(dict(phase='prepare', processed=i, total=len(jobs), accepted=len(kept), rejected=dict(rejected))), flush=True)
    coverage = Counter((r['cluster'], r['split']) for r in kept)
    for cluster in CLUSTERS:
        for split, minimum in [('train', max(4, train // 2)), ('validation', max(2, held // 2)), ('test', max(2, held // 2))]:
            if coverage[cluster, split] < minimum:
                raise RuntimeError(f'Insufficient usable data for {cluster}/{split}: {coverage[cluster,split]}')
    index = ''.join(json.dumps(row) + '\n' for row in kept)
    (out / 'index.jsonl').write_text(index)
    manifest = dict(repo=REPO, revision=REVISION, format='kani-video-rgb-v1', size=64, source_frames=37, frames=16, fps=8,
                    clusters=CLUSTERS, splits=dict(Counter(r['split'] for r in kept)),
                    coverage={cluster: {split: coverage[cluster, split] for split in ['train','validation','test']} for cluster in CLUSTERS},
                    rejected=dict(rejected), index_sha256=hashlib.sha256(index.encode()).hexdigest(),
                    preprocessing='256px standardized clips area-resized to 64px; contiguous 16-frame windows at native 8fps; no flips or time reversal',
                    licensing='Per-clip license and original_url retained in index; no blanket dataset license')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(phase='data_ready', **manifest)), flush=True)


class Videos(Dataset):
    def __init__(self, root, rows, frames=16, augment=False):
        self.root, self.rows, self.frames, self.augment = Path(root), rows, frames, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        pixels = np.load(self.root / row['file'], allow_pickle=False, mmap_mode='r')
        room = len(pixels) - self.frames
        if room < 0:
            raise ValueError('Short video')
        start = int(torch.randint(room + 1, ())) if self.augment else room // 2
        clip = np.array(pixels[start:start + self.frames], copy=True)
        x = torch.from_numpy(clip).permute(3, 0, 1, 2).float() / 127.5 - 1
        return x, CLUSTERS.index(row['cluster'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--train', type=int, default=320); p.add_argument('--held', type=int, default=24)
    a = p.parse_args(); prepare(a.out, a.train, a.held)
