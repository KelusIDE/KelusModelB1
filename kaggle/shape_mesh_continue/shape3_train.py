"""Train a bounded browser-exportable Shape 3 implicit-mesh candidate.

Run with --root containing validated.jsonl and samples/*.npz. This is a new,
small model trained from scratch on real geometry, not a renamed Shape 2 run.
Text and geometry holdouts are grouped by source author. Inference exports contain no source meshes or Python service.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Hold out by source author, not by item. One author's models share style, so a random split overstates
#   generalisation.
# - --max-seconds and --save-every let a time-limited session stop cleanly and leave a checkpoint to resume from.
# - Check that the export runs in the browser before long training. A model that cannot be exported is not useful
#   there however good its scores are.

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kelus.shape3 import LATENT, TOKENS, Shape3, tokenize, words


def field_loss(prediction, target):
    distance = F.l1_loss(prediction.clamp(-0.1, 0.1), target.clamp(-0.1, 0.1))
    mask = target.abs() > 0.002
    classification = F.binary_cross_entropy_with_logits(-prediction[mask] * 50, (target[mask] < 0).float())
    return distance + 0.02 * classification


def split_assets(rows):
    authors = sorted(set(r.get('author') or r['uid'] for r in rows),
                     key=lambda a: hashlib.sha256(a.encode()).hexdigest())
    if len(authors) < 8:
        raise ValueError('Need at least eight independent source authors for a pilot')
    held = set(authors[:max(2, math.ceil(len(authors) * 0.2))])
    train = [r for r in rows if (r.get('author') or r['uid']) not in held]
    validation = [r for r in rows if (r.get('author') or r['uid']) in held]
    if len(train) < 8 or len(validation) < 2:
        raise ValueError('Too few validated independent train/validation assets')
    return train, validation


def evaluate(net, rows, arrays, vocabulary, device):
    net.eval()
    losses, intersections, unions = [], 0, 0
    with torch.no_grad():
        for row in rows:
            data = arrays[row['uid']]
            # Uniform queries only, not the surface-biased training distribution.
            points = torch.tensor(data['points'][-4096:], device=device)
            target = torch.tensor(data['sdf'][-4096:], device=device)
            tokens = torch.tensor([tokenize(row['captions'][0], vocabulary)], device=device)
            latent = net.text(tokens).expand(len(points), -1)
            predicted = net.field(points, latent)
            losses.append(field_loss(predicted, target).item())
            intersections += int(((predicted < 0) & (target < 0)).sum())
            unions += int(((predicted < 0) | (target < 0)).sum())
    net.train()
    return {'validation_text_field_loss': float(np.mean(losses)),
            'validation_occupancy_iou': intersections / max(1, unions),
            'selection_score': float(np.mean(losses)) + 0.1 * (1 - intersections / max(1, unions))}


def export(net, out, vocabulary):
    net.eval().cpu()
    torch.onnx.export(net.text, (torch.ones((1, TOKENS), dtype=torch.long),), out / 'text.onnx',
                      input_names=['tokens'], output_names=['latent'], opset_version=17, dynamo=False)
    torch.onnx.export(net.field, (torch.zeros((16, 3)), torch.zeros((16, LATENT))), out / 'field.onnx',
                      input_names=['points', 'latent'], output_names=['sdf'], opset_version=17,
                      dynamic_axes={'points': {0: 'queries'}, 'latent': {0: 'queries'}, 'sdf': {0: 'queries'}},
                      dynamo=False)
    import onnx
    for name in ('text.onnx', 'field.onnx'):
        onnx.checker.check_model(onnx.load(str(out / name)))
    (out / 'vocabulary.json').write_text(json.dumps(vocabulary, sort_keys=True) + '\n')


def mesh_probes(net, out, vocabulary, validation, device):
    import trimesh
    from skimage.measure import marching_cubes
    net.eval()
    axis = torch.linspace(-1, 1, 96, device=device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(-1, 3)
    prompts = [r['captions'][0] for r in validation[:2]] + ['an anime girl figurine', 'a chibi ninja figurine']
    reports = []
    for index, prompt in enumerate(prompts):
        record = {'prompt': prompt, 'resolution': 96, 'print_quality_approved': False}
        with torch.no_grad():
            latent = net.text(torch.tensor([tokenize(prompt, vocabulary)], device=device))
            values = torch.cat([net.field(chunk, latent.expand(len(chunk), -1))
                                for chunk in xyz.split(8192)]).cpu().numpy().reshape(96, 96, 96)
        try:
            if not np.isfinite(values).all() or not values.min() < 0 < values.max():
                raise ValueError('no finite zero isosurface')
            vertices, faces, _, _ = marching_cubes(values, level=0, spacing=(2 / 95,) * 3,
                                                   gradient_direction='ascent')
            mesh = trimesh.Trimesh(vertices=vertices - 1, faces=faces, process=True)
            trimesh.repair.fix_normals(mesh, multibody=True)
            mesh.export(out / f'probe-{index}.stl')
            record.update(file=f'probe-{index}.stl', triangles=len(mesh.faces), watertight=bool(mesh.is_watertight),
                          components=len(mesh.split(only_watertight=False)),
                          dimensions_normalized=mesh.extents.tolist(),
                          units='normalized coordinates; not millimetres',
                          boundary_touch=bool((np.abs(mesh.vertices) > 0.999).any()))
        except Exception as error:
            record['error'] = str(error)
        reports.append(record)
    (out / 'mesh-probes.json').write_text(json.dumps(reports, indent=2) + '\n')
    net.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--max-seconds', type=int, default=3600)
    parser.add_argument('--save-every', type=int, default=250)
    parser.add_argument('--device', choices=['cuda', 'mps', 'cpu'], default='cuda')
    args = parser.parse_args()
    if min(args.steps, args.max_seconds, args.save_every) <= 0:
        parser.error('positive training budgets required')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'recipe.json').exists():
        raise ValueError('Refusing to overwrite a previous training run')
    torch.manual_seed(7743)
    rng, python_rng = np.random.default_rng(7743), random.Random(7743)
    rows = [json.loads(line) for line in (args.root / 'validated.jsonl').read_text().splitlines() if line.strip()]
    if len(rows) < 12 or not all(r.get('training_eligible') for r in rows):
        raise ValueError('Need at least 12 validated, license-eligible meshes; refusing a fake data run')
    train, validation = split_assets(rows)
    counts = collections.Counter(word for r in train for caption in r['captions'] for word in words(caption))
    vocabulary = {word: i + 2 for i, (word, _) in enumerate(counts.most_common(4094))}
    arrays = {}
    for row in rows:
        with np.load(args.root / row['samples'], allow_pickle=False) as archive:
            arrays[row['uid']] = {key: archive[key] for key in ('surface', 'points', 'sdf')}
        if not all(np.isfinite(a).all() for a in arrays[row['uid']].values()):
            raise ValueError('Nonfinite geometry samples')
    device = torch.device(args.device)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; refusing accidental CPU cloud training')
    net = Shape3(len(vocabulary) + 2).to(device)
    old_vocabulary = json.loads((args.parent.parent / 'vocabulary.json').read_text())
    if vocabulary != old_vocabulary:
        raise ValueError('Parent vocabulary differs; refusing incompatible continuation')
    net.load_state_dict(torch.load(args.parent, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=1e-5)
    dataset_sha = hashlib.sha256((args.root / 'validated.jsonl').read_bytes()).hexdigest()
    recipe = {'name': 'Kani mesh continuation for Shape 2 experiment', 'parent_architecture': 'Shape 3 implicit geometry', 'parent_sha256': hashlib.sha256(args.parent.read_bytes()).hexdigest(), 'stage': 'experimental candidate', 'from_scratch': True,
              'browser_local_inference': True, 'auto_deploy': False, 'source': 'TRELLIS-500K / Objaverse',
              'dataset_sha256': dataset_sha, 'steps': args.steps, 'max_seconds': args.max_seconds,
              'train_assets': len(train), 'validation_assets': len(validation),
              'train_uids': [r['uid'] for r in train], 'validation_uids': [r['uid'] for r in validation],
              'split_group': 'source author', 'parameters': sum(p.numel() for p in net.parameters()),
              'limitations': ['small pilot; no release quality claim', 'approximate signed-distance magnitudes',
                              'author grouping does not detect all cross-author remixes',
                              'watertightness does not certify printability', 'source axes are not semantically aligned']}
    (args.out / 'recipe.json').write_text(json.dumps(recipe, indent=2) + '\n')
    # Keep attribution and the exact accepted data manifest with the trained output.
    shutil.copy(args.root / 'validated.jsonl', args.out / 'attribution.jsonl')
    start = time.monotonic()
    initial = evaluate(net, validation, arrays, vocabulary, device)
    best, stale = initial['selection_score'], 0
    torch.save(net.state_dict(), args.out / 'best.pt')
    (args.out / 'baseline.json').write_text(json.dumps(initial, indent=2) + '\n')
    print(json.dumps({'step': 0, **initial, **{'parameters': recipe['parameters']}}), flush=True)
    with (args.out / 'metrics.jsonl').open('a') as log:
        for step in range(1, args.steps + 1):
            batch = python_rng.sample(train, min(4, len(train)))
            surfaces, points, targets, tokens = [], [], [], []
            for row in batch:
                data = arrays[row['uid']]
                surfaces.append(data['surface'][rng.integers(0, len(data['surface']), 2048)])
                indices = rng.integers(0, len(data['points']), 2048)
                points.append(data['points'][indices]); targets.append(data['sdf'][indices])
                tokens.append(tokenize(python_rng.choice(row['captions']), vocabulary))
            cloud = torch.tensor(np.array(surfaces), device=device)
            xyz = torch.tensor(np.array(points), device=device)
            target = torch.tensor(np.array(targets), device=device)
            text = torch.tensor(tokens, device=device)
            geometry_latent = net.geometry(cloud)
            text_latent = net.text(text)
            def decode(latent):
                expanded = latent[:, None, :].expand(-1, xyz.shape[1], -1)
                return net.field(xyz.reshape(-1, 3), expanded.reshape(-1, LATENT)).reshape_as(target)
            geometry_loss = field_loss(decode(geometry_latent), target)
            text_loss = field_loss(decode(text_latent), target)
            alignment = F.mse_loss(text_latent, geometry_latent.detach())
            loss = geometry_loss + text_loss + 0.05 * alignment + 1e-4 * geometry_latent.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
            expired = time.monotonic() - start >= args.max_seconds
            if step == 1 or step % 25 == 0:
                record = {'step': step, 'loss': loss.item(), 'geometry_loss': geometry_loss.item(),
                          'text_loss': text_loss.item(), 'elapsed_seconds': round(time.monotonic() - start, 1)}
                log.write(json.dumps(record) + '\n'); log.flush(); print(json.dumps(record), flush=True)
                (args.out / 'status.json').write_text(json.dumps({'state': 'training', **record}) + '\n')
            if step % args.save_every == 0 or step == args.steps or expired:
                metrics = evaluate(net, validation, arrays, vocabulary, device)
                record = {'step': step, **metrics, 'elapsed_seconds': round(time.monotonic() - start, 1)}
                log.write(json.dumps(record) + '\n'); log.flush(); print(json.dumps(record), flush=True)
                torch.save(net.state_dict(), args.out / 'latest.pt')
                if metrics['selection_score'] < best:
                    best, stale = metrics['selection_score'], 0
                    torch.save(net.state_dict(), args.out / 'best.pt')
                else:
                    stale += 1
                if expired or stale >= 6:
                    break
    net.load_state_dict(torch.load(args.out / 'best.pt', map_location=device, weights_only=True))
    final = evaluate(net, validation, arrays, vocabulary, device)
    mesh_probes(net, args.out, vocabulary, validation, device)
    export(net, args.out, vocabulary)
    manifest = {**recipe, 'format': 'kani-shape3-implicit-v1', 'tokens': TOKENS, 'latent': LATENT,
                'bounds': [-1, 1], 'inside_is_negative': True, 'models': {'text': 'text.onnx', 'field': 'field.onnx'},
                'tokenizer': 'lowercase ASCII alphanumeric words; unknown=1, padding=0',
                'metrics': final, 'parent_baseline': initial,
                'improved_over_parent': final['selection_score'] < initial['selection_score'] and
                    final['validation_occupancy_iou'] > initial['validation_occupancy_iou'],
                'release_approved': False}
    (args.out / 'shape3.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.out / 'status.json').write_text(json.dumps({'state': 'complete', 'step': step,
        'reason': 'time budget' if expired else ('validation patience' if stale >= 6 else 'step target'), 'metrics': final, 'release_approved': False}) + '\n')
    print('Training and browser ONNX export complete; candidate remains unreleased.', flush=True)


if __name__ == '__main__':
    main()
