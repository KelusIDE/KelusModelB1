"""Teach our own Aspectus 2 picture describer to answer questions about an image (VQA v2 plus rendered practice
images).

See kaggle/aspectus/VQA.md for the data, credits and the Kaggle kernel.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Split by image. Several questions share one picture, so splitting by question leaks the picture into the test.
# - Loss covers the answer and EOS only. The question is context, not something the model should learn to write.
# - Reject examples that are too long instead of cutting them. A cut-off answer teaches the wrong ending.
# - Use a different font or layout for validation and test renders than for training, so the score shows reading
#   rather than memorising one font.

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from kani_aspectus import Aspectus, mlx_weights, read_safetensors, save_safetensors
from tokenizer import from_dict
from vqa_data import QUESTION_FORMAT, pack, pixels, prefix


def training_precision(device):
    return 'bf16' if device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8 else 'fp32'


def autocast(device, precision):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16')


def require_finite(value, out, phase, step, total_steps):
    if not math.isfinite(float(value)):
        (out / 'status.json').write_text(json.dumps(dict(state='failed', phase=phase, step=step,
                                                       total_steps=total_steps, released=False,
                                                       error=f'Nonfinite {phase}')))
        raise RuntimeError(f'Nonfinite {phase}; stopping without releasing weights')


class Questions(Dataset):
    def __init__(self, root, rows, tokenizer, config):
        self.root, self.rows, self.tokenizer, self.config = root, rows, tokenizer, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / row['image']) as image:
            image = pixels(image, self.config['image_size'])
        tokens, mask = pack(self.tokenizer, row['question'], row['answer'], self.config['max_tokens'])
        return torch.from_numpy(image), torch.from_numpy(tokens), torch.from_numpy(mask)


def answer_loss(model, batch, device):
    image, tokens, mask = [value.to(device) for value in batch]
    style = torch.full((len(image),), model.vqa_style, device=device, dtype=torch.long)
    logits = model.decode(tokens[:, :-1], model.encode(image), style).float()
    losses = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction='none').reshape_as(mask)
    return (losses * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def generate(model, image, question, tokenizer, config, device, max_new=48):
    lead = [257] + tokenizer.encode(prefix(question))
    if len(lead) >= config['max_tokens']:
        raise ValueError('Question exceeds context')
    tokens = torch.tensor([lead], device=device)
    picture = model.encode(torch.from_numpy(image).to(device)[None])
    style = torch.tensor([model.vqa_style], device=device)
    result = []
    for _ in range(min(max_new, config['max_tokens'] - len(lead) + 1)):
        logits = model.decode(tokens, picture, style)[:, -1].float()
        logits[:, [256, 257, 259, 260]] = -torch.inf
        token = int(logits.argmax(-1).item())
        if token == 258:
            break
        result.append(token)
        tokens = torch.cat([tokens, torch.tensor([[token]], device=device)], dim=1)
    return tokenizer.decode(result).strip()


def normalize(text):
    return ' '.join(text.lower().strip().rstrip('.').split())


@torch.no_grad()
def evaluate(model, loader, sample_rows, data, tokenizer, config, device, full=False, precision='fp32'):
    model.eval()
    total, count = 0., 0.
    for batch in loader:
        weight = float(batch[2].sum())
        with autocast(device, precision):
            loss = answer_loss(model, batch, device)
        total += float(loss) * weight
        count += weight
    result = {'validation_loss': total / max(1, count)}
    if full and math.isfinite(result['validation_loss']):
        samples, by_category = [], {}
        for row in sample_rows:
            with Image.open(data / row['image']) as image:
                image = pixels(image, config['image_size'])
            with autocast(device, precision):
                prediction = generate(model, image, row['question'], tokenizer, config, device)
                blank = generate(model, np.full_like(image, 255), row['question'], tokenizer, config, device)
            correct = normalize(prediction) == normalize(row['answer'])
            scores = by_category.setdefault(row['category'], [])
            scores.append(int(correct))
            samples.append(dict(image_id=row['image_id'], question=row['question'], expected=row['answer'],
                                prediction=prediction, blank_prediction=blank, exact_match=correct))
        result.update(exact_match=sum(s['exact_match'] for s in samples) / max(1, len(samples)),
                      image_changes_answer=sum(s['prediction'] != s['blank_prediction'] for s in samples) / max(1, len(samples)),
                      categories={key: sum(values) / len(values) for key, values in by_category.items()}, samples=samples)
    model.train()
    return result


def train(args):
    torch.manual_seed(811)
    random.seed(811)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    precision = training_precision(device)
    config = json.loads((args.parent / 'config.json').read_text())
    config['question_format'] = QUESTION_FORMAT
    classes = json.loads((args.parent / 'classes.json').read_text())
    tokenizer_json = json.loads(args.tokenizer.read_text())
    tokenizer = from_dict(tokenizer_json)
    rows = [json.loads(line) for line in (args.data / 'index.jsonl').read_text().splitlines()]
    accepted, rejected = [], 0
    for row in rows:
        try:
            pack(tokenizer, row['question'], row['answer'], config['max_tokens'])
            accepted.append(row)
        except ValueError:
            rejected += 1
    train_rows = [r for r in accepted if r['split'] == 'train']
    val_rows = [r for r in accepted if r['split'] == 'validation']
    if not train_rows or not val_rows:
        raise ValueError('Both training and validation images are required')
    if {r['image_id'] for r in train_rows} & {r['image_id'] for r in val_rows}:
        raise ValueError('Training and validation images overlap')
    random.shuffle(val_rows)
    val_rows = val_rows[:256]
    samples = []
    for category in sorted({r['category'] for r in val_rows}):
        samples.extend([r for r in val_rows if r['category'] == category][:4])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in [('config.json', config), ('classes.json', classes), ('tokenizer.json', tokenizer_json)]:
        (args.out / name).write_text(json.dumps(content))
    summary = dict(accepted=len(accepted), rejected_context=rejected, splits=dict(Counter(r['split'] for r in accepted)),
                   sources=dict(Counter(r['source'] for r in accepted)), parent=str(args.parent), released=False)
    (args.out / 'data-summary.json').write_text(json.dumps(summary))
    model = Aspectus(config, tokenizer.vocab_size, len(classes['names']))
    original = read_safetensors(args.parent / 'best.safetensors')
    state = {key: torch.from_numpy(value.transpose(0, 3, 1, 2).copy() if value.ndim == 4 else value.copy()) for key, value in original.items()}
    model.load_state_dict(state, strict=True)
    del original, state
    model.vqa_style = config['styles'].index('caption')
    model.to(device).train()
    for parameter in model.label_head.parameters():
        parameter.requires_grad_(False)
    train_loader = DataLoader(Questions(args.data, train_rows, tokenizer, config), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == 'cuda')
    val_loader = DataLoader(Questions(args.data, val_rows, tokenizer, config), batch_size=args.batch, num_workers=args.workers)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=.01)
    print(json.dumps(dict(phase='baseline', precision=precision, batch=args.batch, accumulate=args.accumulate)), flush=True)
    baseline = evaluate(model, val_loader, samples, args.data, tokenizer, config, device, full=True, precision=precision)
    require_finite(baseline['validation_loss'], args.out, 'baseline loss', 0, args.steps)
    (args.out / 'baseline.json').write_text(json.dumps(baseline))
    print(json.dumps(dict(phase='baseline', precision=precision, **baseline)), flush=True)
    best, started, iterator, step = baseline['validation_loss'], time.monotonic(), iter(train_loader), 0
    (args.out / 'status.json').write_text(json.dumps({'state': 'training', 'step': 0, 'total_steps': args.steps}))
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        value = 0.
        rate = args.lr * min(step / 100, 1) * (.1 + .9 * (1 + math.cos(math.pi * step / args.steps)) / 2)
        for group in optimizer.param_groups:
            group['lr'] = rate
        for _ in range(args.accumulate):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)
            with autocast(device, precision):
                loss = answer_loss(model, batch, device)
            require_finite(loss.detach(), args.out, 'answer loss', step, args.steps)
            value += float(loss.detach()) / args.accumulate
            (loss / args.accumulate).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        require_finite(norm, args.out, 'gradient norm', step, args.steps)
        optimizer.step()
        timed_out = time.monotonic() - started > args.hours * 3600
        if step % 20 == 0:
            print(json.dumps(dict(step=step, total_steps=args.steps, loss=value, hours=(time.monotonic()-started)/3600)), flush=True)
        if step % 250 == 0 or step == args.steps or timed_out:
            metrics = evaluate(model, val_loader, samples, args.data, tokenizer, config, device, precision=precision)
            require_finite(metrics['validation_loss'], args.out, 'validation loss', step, args.steps)
            if metrics['validation_loss'] < best:
                best = metrics['validation_loss']
                save_safetensors(args.out / 'best.safetensors', mlx_weights(model))
            status = dict(state='training', step=step, total_steps=args.steps, loss=value, best_validation_loss=best, **metrics)
            (args.out / 'status.json').write_text(json.dumps(status))
            print(json.dumps(status), flush=True)
            if timed_out:
                break
    save_safetensors(args.out / 'latest.safetensors', mlx_weights(model))
    status = dict(state='complete' if step == args.steps else 'time_limit', step=step, total_steps=args.steps, released=False)
    final = evaluate(model, val_loader, samples, args.data, tokenizer, config, device, full=True, precision=precision)
    require_finite(final['validation_loss'], args.out, 'final validation loss', step, args.steps)
    status.update(final)
    (args.out / 'status.json').write_text(json.dumps(status))
    (args.out / 'evaluation.json').write_text(json.dumps({'baseline': baseline, 'latest': final, 'release_requires_review': True}))
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['parent', 'tokenizer', 'data', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--accumulate', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--hours', type=float, default=9.)
    parser.add_argument('--workers', type=int, default=2)
    train(parser.parse_args())
