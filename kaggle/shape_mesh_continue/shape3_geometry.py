"""Validate source meshes and build deterministic signed-distance training samples.

Only watertight, consistently wound source meshes pass. Distance magnitude is a
nearest-sampled-surface approximation; inside/outside is ray-tested on the mesh.
Neither this filter nor successful reconstruction certifies physical printability.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.spatial import cKDTree
import trimesh


def samples(path, seed=7743, count=32768):
    scene = trimesh.load(path, force='scene')
    mesh = scene.to_mesh()
    if len(mesh.faces) < 100 or len(mesh.faces) > 2_000_000:
        raise ValueError('source face count outside 100..2000000')
    # GLB stores duplicated vertices at UV/normal seams. Weld positions only;
    # textures are deliberately not a supervision target for STL geometry.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if not np.isfinite(mesh.vertices).all() or not mesh.is_watertight:
        raise ValueError('source is not finite, watertight and consistently wound')
    trimesh.repair.fix_normals(mesh, multibody=True)
    if not mesh.is_winding_consistent:
        raise ValueError('source winding remains inconsistent')
    if not mesh.is_volume:
        raise ValueError('source has invalid oriented volume')
    size = float(mesh.extents.max())
    if size <= 0:
        raise ValueError('empty source extent')
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1.8 / size)
    rng = np.random.default_rng(seed)
    surface, _ = trimesh.sample.sample_surface(mesh, 131072, seed=seed)
    n_surface = count // 8
    n_near = count * 5 // 8
    near = surface[rng.integers(0, len(surface), n_near)]
    sigma = rng.choice([0.003, 0.01, 0.03, 0.08], size=(n_near, 1))
    near = near + rng.normal(size=near.shape) * sigma
    queries = np.concatenate((surface[:n_surface], near, rng.uniform(-1, 1, (count - n_surface - n_near, 3))))
    distance = cKDTree(surface).query(queries, workers=2)[0]
    inside = np.concatenate([mesh.contains(chunk) for chunk in np.array_split(queries, 16)])
    sdf = np.where(inside, -distance, distance)
    sdf[:n_surface] = 0
    if inside.mean() < 0.01 or inside.mean() > 0.95:
        raise ValueError('degenerate inside/outside sample distribution')
    return dict(surface=surface[rng.choice(len(surface), 8192, replace=False)].astype('float32'),
                points=queries.astype('float32'), sdf=sdf.astype('float32')), {
                    'faces': len(mesh.faces), 'source_components': len(mesh.split(only_watertight=False)),
                    'normalized_volume': float(mesh.volume), 'inside_fraction': float(inside.mean()),
                    'normalized_max_extent': 1.8,
                    'distance_target': 'sampled_surface_magnitude_with_mesh_ray_sign'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--count', type=int, default=32768)
    args = parser.parse_args()
    root = args.root
    (root / 'samples').mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (root / 'assets.jsonl').read_text().splitlines() if line.strip()]
    prior = root / 'validated.jsonl'
    cache = {r['uid']: r for r in (json.loads(line) for line in prior.read_text().splitlines())} if prior.exists() else {}
    prior_errors = root / 'geometry-errors.jsonl'
    failed = {r['uid']: r for r in (json.loads(line) for line in prior_errors.read_text().splitlines())} if prior_errors.exists() else {}
    accepted, errors, seen = [], [], set()
    for row in rows:
        start = time.monotonic()
        try:
            if row['uid'] in cache and (root / cache[row['uid']]['samples']).exists():
                accepted.append(cache[row['uid']])
                continue
            if row['uid'] in failed and 'face count outside' not in failed[row['uid']]['error']:
                errors.append(failed[row['uid']])
                continue
            caption = row['captions'][0].lower()
            if re.search(r'\b(village|town|building|house|room|store|street|landscape|diorama)\b', caption):
                raise ValueError('scene/background caption; not a standalone figure')
            if not re.search(r'\b(anime|chibi|figurine|statue|sculpture|character|miniature)\b', caption):
                raise ValueError('caption lacks an explicit figure category')
            if not row.get('license_allowed') or row['license']['slug'] not in ('by', 'cc0'):
                raise ValueError('license not allowed')
            path = root / row['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['asset_sha256']:
                raise ValueError('source file hash mismatch')
            data, stats = samples(path, count=args.count)
            # Canonical sampled geometry fingerprint catches byte-identical geometry after normalization.
            fingerprint = hashlib.sha256(data['surface'].tobytes()).hexdigest()
            if fingerprint in seen:
                raise ValueError('duplicate normalized samples')
            seen.add(fingerprint)
            output = 'samples/' + row['uid'] + '.npz'
            np.savez_compressed(root / output, **data)
            accepted.append({**row, 'samples': output, 'geometry_stats': stats,
                             'geometry_status': 'source_volume_validated', 'training_eligible': True})
            print(f'accepted {len(accepted)}: {row["asset_name"]} ({time.monotonic() - start:.1f}s)', flush=True)
        except Exception as error:
            errors.append({'uid': row.get('uid'), 'error': str(error)})
            print(f'rejected {row.get("asset_name")}: {error}', flush=True)
        (root / 'validated.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in accepted))
        (root / 'geometry-errors.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in errors))
    print(json.dumps({'accepted': len(accepted), 'rejected': len(errors)}), flush=True)


if __name__ == '__main__':
    main()
