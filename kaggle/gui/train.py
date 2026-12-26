"""Screenshot/action supervised training on the project's own Aspectus weights."""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Split by task, not by screenshot. Frames from one task look almost the same, so splitting them leaks answers into
#   the test.
# - Run the blank-image and shuffled-image controls. If the model scores nearly as well without the right screenshot,
#   it is guessing from the instruction text.
# - Predicted actions are proposals. Show them to a person, and never let a model click or type on a real computer
#   without someone watching.
# - When the image grid grows (10x10 to 28x28 here), the position embeddings are interpolated from the parent's. Give
#   the model time to adapt before judging it.

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from safetensors.torch import save_file

from actions import ACTIONS
from data import from_canvas, pack, point_labels
from model import initialize
from tokenizer import from_dict


class Screens(Dataset):
    def __init__(self, root, rows, tokenizer, config):
        self.root, self.rows, self.tokenizer, self.config = root, rows, tokenizer, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        pixels = np.asarray(Image.open(self.root / row['image']).convert('RGB'), np.uint8).copy()
        ids, mask, query = pack(self.tokenizer, row, self.config['max_tokens'])
        points, point_mask = point_labels(row['action'], row['transform'])
        return tuple(torch.as_tensor(value) for value in
                     (pixels, ids, mask, query, ACTIONS.index(row['action']['action']), points, point_mask))


def finite(value, name):
    if not math.isfinite(float(value.detach() if torch.is_tensor(value) else value)):
        raise RuntimeError(f'Nonfinite {name}; previous checkpoint is preserved')


def balanced(rows, count):
    groups = defaultdict(list)
    for row in rows:
        groups[row['action']['action']].append(row)
    for group in groups.values():
        random.Random(811).shuffle(group)
    result = []
    while len(result) < count and any(groups.values()):
        for kind in sorted(groups):
            if groups[kind] and len(result) < count:
                result.append(groups[kind].pop())
    return result


@torch.no_grad()
def evaluate(model, data, rows, tokenizer, config, device, control=None):
    model.eval()
    dataset = Screens(data, rows, tokenizer, config)
    results, losses = [], []
    for i, row in enumerate(rows):
        batch = [value[None].to(device) for value in dataset[i]]
        if control == 'blank':
            batch[0].fill_(255)
        elif control == 'shuffled':
            batch[0] = dataset[(i + 1) % len(rows)][0][None].to(device)
        loss, actions, pointers, offsets = model(*batch)
        finite(loss, 'validation loss')
        losses.append(float(loss))
        action = ACTIONS[int(actions[0].argmax())]
        coords = model.coordinates(pointers, offsets)[0].cpu().tolist()
        distances, predicted = [], []
        for j, key in enumerate(('point', 'to')):
            if key not in row['action']:
                continue
            try:
                point = from_canvas(coords[j], row['transform'])
                predicted.append(point)
                distances.append(math.dist(point, row['action'][key]))
            except ValueError:
                predicted.append(None)
                distances.append(2.)
        bbox = row.get('bbox')
        hit = None
        if bbox is not None:
            p = predicted[0] if predicted else None
            hit = bool(action == 'click' and p and bbox[0] <= p[0] <= bbox[2] and bbox[1] <= p[1] <= bbox[3])
        results.append(dict(task_id=row['task_id'], source=row['source'], expected=row['action']['action'],
                            predicted=action, action_correct=action == row['action']['action'],
                            distance=sum(distances) / len(distances) if distances else None,
                            point=predicted, bbox_hit=hit))
    by_action = defaultdict(list)
    for row in results:
        by_action[row['expected']].append(row['action_correct'])
    distances = [r['distance'] for r in results if r['distance'] is not None]
    hits = [r['bbox_hit'] for r in results if r['bbox_hit'] is not None]
    return dict(loss=sum(losses) / len(losses), n=len(results),
                action_accuracy=sum(r['action_correct'] for r in results) / len(results),
                per_action={k: dict(n=len(v), accuracy=sum(v) / len(v)) for k, v in by_action.items()},
                point_distance=sum(distances) / len(distances) if distances else None,
                point_within_002=sum(d <= .02 for d in distances) / len(distances) if distances else None,
                bbox_hit_rate=sum(hits) / len(hits) if hits else None, samples=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--hours', type=float, default=7.)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-5)
    a = parser.parse_args()
    rank, world, local = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('LOCAL_RANK', 0))
    device = torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    torch.manual_seed(811)
    random.seed(811)
    a.out.mkdir(parents=True, exist_ok=True)
    tokenizer_json = json.loads(a.tokenizer.read_text())
    tokenizer = from_dict(tokenizer_json)
    config = json.loads((a.parent / 'config.json').read_text())
    data_manifest = json.loads((a.data / 'manifest.json').read_text())
    classes = json.loads((a.parent / 'classes.json').read_text())
    config.update(image_size=data_manifest['size'], max_tokens=320, format='kani-gui-v1',
                  classes=len(classes.get('names', classes.get('labels', []))), vocab_size=tokenizer.vocab_size,
                  allowed_actions=sorted(data_manifest['actions']))
    rows, rejected = [], 0
    for line in (a.data / 'index.jsonl').read_text().splitlines():
        row = json.loads(line)
        try:
            pack(tokenizer, row, config['max_tokens'])
            rows.append(row)
        except ValueError:
            rejected += 1
    train_rows = [r for r in rows if r['split'] == 'train']
    config['allowed_actions'] = sorted({r['action']['action'] for r in train_rows})
    validation = balanced([r for r in rows if r['split'] == 'validation'], 128)
    test = balanced([r for r in rows if r['split'] == 'test'], 128)
    benchmark = [r for r in rows if r['split'] == 'benchmark']
    if min(len(train_rows), len(validation), len(test), len(benchmark)) < 32:
        raise RuntimeError('Not enough examples after context filtering')
    model = initialize(a.parent, config, tokenizer.vocab_size, config['classes']).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=.01)
    wrapped = DistributedDataParallel(model, device_ids=[local]) if world > 1 else model
    dataset = Screens(a.data, train_rows, tokenizer, config)
    sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=811) if world > 1 else None
    loader = DataLoader(dataset, batch_size=a.batch, sampler=sampler, shuffle=sampler is None,
                        num_workers=2, pin_memory=device.type == 'cuda')
    if rank == 0:
        for name, value in (('config.json', config), ('tokenizer.json', tokenizer_json), ('data-manifest.json', data_manifest)):
            (a.out / name).write_text(json.dumps(value, indent=2))
        print(json.dumps(dict(phase='baseline', parameters=sum(p.numel() for p in model.parameters()), world=world,
                              precision='float32', train=len(train_rows), validation=len(validation), rejected_context=rejected)), flush=True)
        baseline = evaluate(model, a.data, validation, tokenizer, config, device)
        (a.out / 'baseline.json').write_text(json.dumps(baseline))
    if world > 1:
        dist.barrier()
    best, epoch, started, iterator = float('inf'), 0, time.monotonic(), iter(loader)

    def save(step, score=None):
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, config=config,
                        data_sha256=hashlib.sha256((a.data / 'index.jsonl').read_bytes()).hexdigest()), a.out / 'checkpoint.tmp')
        (a.out / 'checkpoint.tmp').replace(a.out / 'checkpoint.pt')
        if score is not None:
            save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(a.out / 'best.tmp.safetensors'))
            (a.out / 'best.tmp.safetensors').replace(a.out / 'best.safetensors')
            (a.out / 'validation.json').write_text(json.dumps(score))

    last = None
    for step in range(1, a.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        rate = a.lr * min(step / 100, 1) * (.1 + .9 * (1 + math.cos(math.pi * step / a.steps)) / 2)
        for group in optimizer.param_groups:
            group['lr'] = rate
        total = 0.
        for _ in range(a.accumulate):
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                if sampler:
                    sampler.set_epoch(epoch)
                iterator = iter(loader)
                batch = next(iterator)
            batch = [value.to(device) for value in batch]
            loss = wrapped(*batch)[0]
            finite(loss, 'training loss')
            (loss / a.accumulate).backward()
            total += float(loss.detach()) / a.accumulate
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        # Both ranks use the same stop decision even if their clocks straddle the budget.
        stop = torch.tensor(int(time.monotonic() - started >= a.hours * 3600 or step == a.steps), device=device)
        if world > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if rank == 0 and (step == 1 or step % 10 == 0):
            elapsed = time.monotonic() - started
            last = dict(state='training', step=step, total_steps=a.steps, percent=round(100 * step / a.steps, 2),
                        loss=total, lr=rate, minutes=round(elapsed / 60, 1), eta_minutes=round(elapsed / step * (a.steps - step) / 60, 1), released=False)
            (a.out / 'status.json').write_text(json.dumps(last))
            with (a.out / 'progress.jsonl').open('a') as log:
                log.write(json.dumps(last) + '\n')
            print(json.dumps(last), flush=True)
        if step == 1 or step % 250 == 0 or int(stop):
            if world > 1:
                dist.barrier()
            if rank == 0:
                score = evaluate(model, a.data, validation, tokenizer, config, device)
                improved = score['loss'] < best
                best = min(best, score['loss'])
                save(step, score if improved else None)
                print(json.dumps(dict(phase='validation', step=step, loss=score['loss'], action_accuracy=score['action_accuracy'], point_distance=score['point_distance'])), flush=True)
            if world > 1:
                dist.barrier()
        if int(stop):
            break
    if rank == 0:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(a.out / 'best.safetensors'), device=str(device)))
        held = evaluate(model, a.data, test, tokenizer, config, device)
        screenspot = evaluate(model, a.data, benchmark, tokenizer, config, device)
        controls = benchmark[:64]
        real = evaluate(model, a.data, controls, tokenizer, config, device)
        blank = evaluate(model, a.data, controls, tokenizer, config, device, 'blank')
        shuffled = evaluate(model, a.data, controls, tokenizer, config, device, 'shuffled')
        report = dict(step=step, test=held, screenspot_v2_desktop=screenspot,
                      controls=dict(n=len(controls), real=real['bbox_hit_rate'], blank=blank['bbox_hit_rate'], shuffled=shuffled['bbox_hit_rate']),
                      released=False, note='Offline action prediction only. No live computer actions or workflow-success claims.')
        (a.out / 'evaluation.json').write_text(json.dumps(report, indent=2))
        (a.out / 'status.json').write_text(json.dumps(dict(state='complete' if step == a.steps else 'time_limit', step=step, total_steps=a.steps,
                                                        screenspot_hit_rate=screenspot['bbox_hit_rate'], test_action_accuracy=held['action_accuracy'], released=False)))
        print(json.dumps(dict(phase='complete', step=step, screenspot_hit_rate=screenspot['bbox_hit_rate'], released=False)), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
