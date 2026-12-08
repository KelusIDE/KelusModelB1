"""Cide's instruction tuning on a Kaggle GPU (Cide 4.8, 2026-11-08): kelus.gpu_train instruct's recipe in PyTorch.

The Mac trains Cide with MLX (training-runs/cide-4-8.sh: about 5 hours for 6,000 steps). This runs the same steps on
one Kaggle GPU with the same pieces: the model (kaggle/kani_advanced.py's Kani, whose weights kelus loads), the token
windows (kelus.data.Dataset.batch with length groups of 128, padded to a multiple of 128), the loss (mean over
assistant tokens), AdamW (betas 0.9/0.999, epsilon 1e-8, decay 0.01 on matrices only, global clipping at 1.0) and the
learning rate (warmup over 50 steps, cosine down to a tenth). T4s have no bfloat16, so it uses float16 with loss
scaling; a step whose gradients overflow is redone, not counted. The text is tokenized on the Mac (`pack`, with
kelus's own tokenizer), so Kaggle needs no kelus code and no internet.

    .venv/bin/python -I kaggle/cide_instruct.py pack --parent training-runs/cide-4-7-eval/s6000.npz \
        --data data/cide-v17.jsonl --out ~/Downloads/cide-4-8-kaggle          # the Kaggle dataset folder
    python cide_instruct.py train --input /kaggle/input --run /kaggle/working/cide-4-8     # kaggle/cide-4-8.ipynb

--run gets s3000.npz and s6000.npz (weights in kelus's format, the snapshots training-runs/cide-4-8.sh tests), best.npz
(lowest validation loss), checkpoint.pt + progress.json (a stopped session continues from these in the next one when
this notebook's output is attached), log.jsonl and status.json. The tests stay on the Mac.
"""
import argparse
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_header(path):
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive['header']))


# ---------------------------------------------------------------- on the Mac: tokens for Kaggle

def pack(args):
    sys.path.insert(0, str(HERE.parent))
    from kelus.data import Dataset
    from kelus.model import Model
    from kelus.tokenizer import PAD
    model, header, _ = Model.load(args.parent)
    if model.config.positions != 'rope' or not model.config.tie_embeddings or model.config.dropout:
        raise SystemExit('Expected a rotary, tied-embedding checkpoint without dropout (what kani_advanced.Kani builds)')
    dataset = Dataset(args.data, seed=42, tokenizer=model.tokenizer, rust_tokenizer=args.rust_tokenizer)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    arrays, lengths = {}, {}
    for split, examples in (('train', dataset.training), ('validation', dataset.validation)):
        tokens = np.concatenate([t for t, _ in examples])
        if tokens.max() >= 65536 or tokens.min() < 0:
            raise SystemExit('Token ids do not fit 16 bits')
        arrays[f'{split}_tokens'] = tokens.astype(np.uint16)
        arrays[f'{split}_mask'] = np.concatenate([m for _, m in examples]).astype(bool)
        arrays[f'{split}_offsets'] = np.concatenate([[0], np.cumsum([len(t) for t, _ in examples])]).astype(np.int64)
        lengths[split] = np.array([len(t) for t, _ in examples])
    meta = {'data': Path(args.data).name, 'data_sha256': dataset.fingerprint, 'parent': Path(args.parent).name,
            'parent_sha256': sha256(args.parent), 'pad': PAD, 'vocab_size': model.config.vocab_size, 'context': model.config.context,
            'training_examples': len(dataset.training), 'validation_examples': len(dataset.validation),
            'dataset_tokens': dataset.token_count, 'tokenizer_backend': dataset.tokenizer_backend,
            'packed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    tokens_path = out / (Path(args.data).stem + '-tokens.npz')
    np.savez_compressed(tokens_path, meta=np.array(json.dumps(meta)), **arrays)
    parent = out / 'parent.npz'
    if parent.exists() and sha256(parent) != meta['parent_sha256']:
        parent.unlink()
    if not parent.exists():
        try:
            os.link(args.parent, parent)
        except OSError:
            shutil.copy2(args.parent, parent)
    train_lengths = np.minimum(lengths['train'], model.config.context + 1) - 1
    print(json.dumps({**meta, 'tokens_file': str(tokens_path), 'parent_file': str(parent),
                      'mean_training_window': round(float(train_lengths.mean()), 1),
                      'windows_over_2048': int((train_lengths > 2048).sum())}, indent=2))


# ---------------------------------------------------------------- the same windows as kelus.data.Dataset

def split_examples(archive, split):
    tokens = archive[f'{split}_tokens'].astype(np.int64)
    mask, offsets = archive[f'{split}_mask'], archive[f'{split}_offsets']
    return [(tokens[a:b], mask[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]


class Windows:
    """kelus.data.Dataset.batch('train', trim=True, group_width=width) without language buckets or last-reply-only."""

    def __init__(self, examples, context, width, pad):
        self.examples, self.context, self.pad = examples, context, pad
        groups = {}
        for index, (tokens, _) in enumerate(examples):
            groups.setdefault(-(-min(context, len(tokens) - 1) // width), []).append(index)
        self.of = [-(-min(context, len(tokens) - 1) // width) for tokens, _ in examples]
        self.members = {g: np.array(i) for g, i in groups.items()}

    def batch(self, batch_size, rng):
        context = self.context
        x = np.full((batch_size, context), self.pad, dtype=np.int64)
        y = np.full((batch_size, context), -1, dtype=np.int64)
        longest, group = 1, None
        for row in range(batch_size):
            if group is not None and group in self.members:
                index = int(rng.choice(self.members[group]))
            else:
                index = int(rng.integers(len(self.examples)))
                group = self.of[index] if group is None else group
            tokens, supervised = self.examples[index]
            candidates = np.flatnonzero(supervised[1:])
            anchor = int(rng.choice(candidates))
            low, high = max(0, anchor - context + 1), min(anchor, max(0, len(tokens) - context - 1))
            start = int(rng.integers(low, high + 1)) if high >= low else low
            length = min(context, len(tokens) - start - 1)
            longest = max(longest, length)
            x[row, :length] = tokens[start:start + length]
            targets = tokens[start + 1:start + length + 1].copy()
            targets[~supervised[start + 1:start + length + 1]] = -1
            y[row, :length] = targets
        return x[:, :longest], y[:, :longest]


def validation_batches(examples, batch_size, context, pad):
    """kelus.data.Dataset.validation_batches: every validation target scored once, with preceding context."""
    windows = []
    for tokens, supervised in examples:
        scored_until = 1
        while scored_until < len(tokens):
            start = max(0, scored_until - context // 2)
            end = min(len(tokens) - 1, start + context)
            targets = tokens[start + 1:end + 1].copy()
            valid = supervised[start + 1:end + 1].copy()
            valid[:max(0, scored_until - start - 1)] = False
            targets[~valid] = -1
            if valid.any():
                windows.append((tokens[start:end], targets))
            scored_until = end + 1
    for offset in range(0, len(windows), batch_size):
        selected = windows[offset:offset + batch_size]
        length = max(len(x) for x, _ in selected)
        x = np.full((len(selected), length), pad, dtype=np.int64)
        y = np.full_like(x, -1)
        for row, (inputs, targets) in enumerate(selected):
            x[row, :len(inputs)] = inputs
            y[row, :len(targets)] = targets
        yield x, y


# ---------------------------------------------------------------- on Kaggle: training

def find(root, pattern, depth=4):
    """Files named `pattern` under root, at most `depth` folders down (Kaggle mounts inputs 1-3 levels deep)."""
    found = []
    for level in range(depth + 1):
        found += glob.glob(str(Path(root) / ('*/' * level) / pattern))
    return sorted(set(found))


def load_parent(path, checkpointing):
    import torch
    from kani_advanced import Kani
    header = read_header(path)
    c = header['config']
    if header.get('format') != 'kelus-b1' or c.get('positions') != 'rope' or not c.get('tie_embeddings') or c.get('dropout', 0):
        raise SystemExit(f'{path}: expected a kelus rotary, tied-embedding checkpoint without dropout')
    net = Kani(c['vocab_size'], c['width'], c['layers'], c['heads'], c['context'], checkpointing)
    with np.load(path, allow_pickle=False) as archive, torch.no_grad():
        for name, target in net.named_parameters():
            parts = name.split('.')
            transpose = False
            if name == 'token.weight':
                source = 'token'
            elif parts[0] == 'final':
                source = 'final.' + ('gain' if parts[-1] == 'weight' else 'bias')
            elif parts[2] in ('norm1', 'norm2'):
                source = f'block{parts[1]}.{parts[2]}.' + ('gain' if parts[-1] == 'weight' else 'bias')
            else:
                source, transpose = f'block{parts[1]}.{parts[2]}', True
            value = archive['parameter.' + source]
            value = value.T if transpose else value
            if tuple(value.shape) != tuple(target.shape) or not np.isfinite(value).all():
                raise SystemExit(f'{path}: bad weight {source}')
            target.copy_(torch.from_numpy(np.ascontiguousarray(value)))
        expected = {'parameter.' + n for n in kelus_names(c['layers'])}
        if set(archive.files) - {'header'} - expected:
            raise SystemExit(f'{path}: weights this model does not have: {sorted(set(archive.files) - {"header"} - expected)[:5]}')
    return net, header


def kelus_names(layers):
    names = ['token', 'final.gain', 'final.bias']
    for i in range(layers):
        names += [f'block{i}.{n}' for n in ('norm1.gain', 'norm1.bias', 'norm2.gain', 'norm2.bias', 'q', 'k', 'v', 'projection', 'up', 'down')]
    return names


def export(net, header, path, metadata):
    from kani_advanced import kani_parameters
    value = {k: v for k, v in header.items() if k != 'optimizer'}
    value['metadata'] = metadata
    temp = Path(str(path) + '.tmp.npz')
    np.savez(temp, header=np.array(json.dumps(value)), **{'parameter.' + k: v for k, v in kani_parameters(net).items()})
    temp.replace(path)


def train(args):
    sys.path.insert(0, str(HERE))
    import torch
    import torch.nn.functional as F
    started = time.monotonic()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('No GPU: Settings → Accelerator → GPU T4 x2 (or P100), then run again.')
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    def one(pattern, what):
        unique = list(dict.fromkeys(find(run, pattern, 0) + find(args.input, pattern)))
        if not unique:
            raise SystemExit(f'No {what} ({pattern}) in {args.input}. Add Input: the dataset made from the {run.name}-kaggle folder.')
        return Path(unique[0]), unique
    tokens_path, all_tokens = one(args.tokens, 'tokenized training data')
    if len(all_tokens) > 1:
        print(f'! several token files attached, using {tokens_path}: {all_tokens}', flush=True)
    with np.load(tokens_path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
        training = split_examples(archive, 'train')
        validation = split_examples(archive, 'validation')
    parent_path, parents = one('parent.npz', 'starting checkpoint')
    if args.check_parent:  # with several datasets attached, the parent these tokens were packed for
        matching = [Path(p) for p in parents if sha256(p) == meta['parent_sha256']]
        if not matching:
            raise SystemExit(f'None of {parents} is the checkpoint these tokens were packed for ({meta["parent"]})')
        parent_path = matching[0]
    print(f'attached: {parent_path} and {tokens_path} ({meta["data"]}: {len(training):,} training and '
          f'{len(validation):,} validation conversations)', flush=True)
    if args.validation_examples and args.validation_examples < len(validation):
        keep = np.sort(np.random.default_rng(2401).choice(len(validation), args.validation_examples, replace=False))
        validation = [validation[i] for i in keep]  # the same rows kelus.gpu_train --validation-examples picks

    recipe = {'parent_sha256': meta['parent_sha256'], 'data_sha256': meta['data_sha256'], 'steps': args.steps, 'batch': args.batch,
              'lr': args.lr, 'weight_decay': args.weight_decay, 'seed': args.seed, 'group_width': args.group_width,
              'validation_examples': len(validation)}
    # A checkpoint in this run folder, else the newest one in an attached earlier output of this notebook.
    candidates = [run / 'checkpoint.pt'] if (run / 'checkpoint.pt').exists() else [Path(p) for p in find(args.input, f'{run.name}/checkpoint.pt')]

    def saved_step(path):
        try:
            return json.loads((path.parent / 'progress.json').read_text())['step']
        except (OSError, ValueError, KeyError):
            return -1
    resume = max(candidates, key=saved_step) if candidates else None
    if resume is not None and resume.parent != run:
        for name in os.listdir(resume.parent):  # keep the earlier session's snapshots and log in this output too
            if name.endswith(('.npz', '.jsonl')) and not (run / name).exists():
                shutil.copy2(resume.parent / name, run / name)

    net, header = load_parent(parent_path, args.checkpointing == 'on')
    context, vocab = header['config']['context'], header['config']['vocab_size']
    net.to(device).train()
    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay}, {'params': rest, 'weight_decay': 0.0}],
                                  lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    ampere = device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
    bf16 = args.precision == 'bf16' or (args.precision == 'auto' and ampere)
    # float16 with loss scaling (T4, P100); switched off for good after 30 overflowing batches in a row
    half = {'on': args.precision == 'fp16' or (args.precision == 'auto' and device.type == 'cuda' and not ampere)}
    scaler = torch.amp.GradScaler(device.type, init_scale=2.0 ** 12, enabled=half['on'])

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=bf16 or half['on'])

    def precision():
        return 'bfloat16 autocast' if bf16 else 'float16 autocast with loss scaling' if half['on'] else 'float32'
    windows = Windows(training, context, args.group_width, meta['pad'])
    rng = np.random.default_rng(args.seed)
    step, best, skipped, streak = 0, float('inf'), 0, 0
    if resume is not None:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['recipe'] != recipe:
            raise SystemExit(f'{resume} was trained with a different recipe or data:\n{state["recipe"]}\n{recipe}')
        net.load_state_dict(state['net'])
        optimizer.load_state_dict(state['optimizer'])
        if half['on'] and not state.get('fp16', True):
            half['on'], scaler = False, torch.amp.GradScaler(device.type, enabled=False)
        elif half['on']:
            scaler.load_state_dict(state['scaler'])
        rng.bit_generator.state = state['rng']
        step, best, skipped = state['step'], state['best'], state.get('skipped', 0)
        print(f'continuing from {resume}: step {step:,} of {args.steps:,}', flush=True)
        del state

    def validate():
        net.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y in validation_batches(validation, args.batch, context, meta['pad']):
                x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                with autocast():
                    logits = net(x)
                total += F.cross_entropy(logits.float().reshape(-1, vocab), y.reshape(-1), ignore_index=-1, reduction='sum').item()
                count += int((y >= 0).sum())
        net.train()
        return total / max(count, 1)

    def metadata(**extra):
        return {'parent_steps': header.get('metadata', {}).get('steps', 0), 'parent_sha256': meta['parent_sha256'],
                'data_sha256': meta['data_sha256'], 'data': meta['data'], 'seed': args.seed, 'base_learning_rate': args.lr,
                'training_examples': len(training), 'validation_examples': len(validation), 'dataset_tokens': meta['dataset_tokens'],
                'context_tokens': context, 'training_targets': 'all assistant replies', 'steps': step,
                'trained_on': f'Kaggle {torch.cuda.get_device_name(device) if device.type == "cuda" else device.type} (kaggle/cide_instruct.py)',
                'precision': precision(),
                'trained_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'educational_demo': True, **extra}

    def save_state():
        temp = run / 'checkpoint.tmp.pt'
        torch.save({'net': net.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'rng': rng.bit_generator.state,
                    'step': step, 'best': best, 'skipped': skipped, 'fp16': half['on'], 'recipe': recipe}, temp)
        temp.replace(run / 'checkpoint.pt')
        (run / 'progress.json').write_text(json.dumps({'step': step, 'target_steps': args.steps, 'best_validation_loss': best,
                                                       'recipe': recipe}, indent=2) + '\n')

    def log(row):
        row = {'step': step, 'elapsed_seconds': round(time.monotonic() - started, 1), **row}
        print(json.dumps(row), flush=True)
        with (run / 'log.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        (run / 'status.json').write_text(json.dumps(row, indent=2) + '\n')

    stop = {'signal': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(signal=True))
    if resume is None:
        initial = validate()
        best = initial
        log({'validation_loss': round(initial, 4), 'state': 'starting', 'device': str(device),
             'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
             'precision': precision(), 'training_examples': len(training),
             'validation_examples': len(validation)})
        if not (run / 'best.npz').exists():
            export(net, header, run / 'best.npz', metadata(validation_loss=initial, selection='lowest full-validation loss'))
    warmup = min(50, max(1, args.steps // 10))
    snapshots = {int(s) for s in args.snapshots.split(',') if s}
    window_tokens, window_started, value, norm = 0, time.monotonic(), float('nan'), float('nan')
    while step < args.steps:
        if stop['signal'] or time.monotonic() - started > args.max_hours * 3600:
            save_state()
            log({'state': 'stopped', 'reason': 'session time budget' if not stop['signal'] else 'stopped by Kaggle',
                 'next': 'run again with this output attached to continue'})
            return
        x, y = windows.batch(args.batch, rng)
        width = min(context, -(-x.shape[1] // args.group_width) * args.group_width)
        if width > x.shape[1]:
            x = np.pad(x, ((0, 0), (0, width - x.shape[1])), constant_values=meta['pad'])
            y = np.pad(y, ((0, 0), (0, width - y.shape[1])), constant_values=-1)
        xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        try:
            with autocast():
                logits = net(xt)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab), yt.reshape(-1), ignore_index=-1)
            scaler.scale(loss).backward()
        except torch.OutOfMemoryError:
            del xt, yt
            optimizer.zero_grad(set_to_none=True)
            logits = loss = None
            torch.cuda.empty_cache()
            if net.checkpointing or args.checkpointing == 'off':
                raise
            net.checkpointing = True
            log({'state': 'out of GPU memory at width %d: recomputing activations from now on (slower, smaller)' % width})
            continue
        scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        value = float(loss.detach())
        if not half['on'] and not (math.isfinite(norm) and math.isfinite(value)):
            raise FloatingPointError(f'Nonfinite loss or gradient at step {step}; the last checkpoint is kept')
        progress = max(0, step - warmup) / max(1, args.steps - warmup)
        learning_rate = args.lr * min(1, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        before = scaler.get_scale()
        scaler.step(optimizer)  # with float16, skips the update when a gradient overflowed
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if half['on'] and (not math.isfinite(norm) or not math.isfinite(value) or scaler.get_scale() < before):
            skipped, streak = skipped + 1, streak + 1  # not counted as a step: the next batch is drawn instead
            if streak >= 30:
                half['on'], scaler = False, torch.amp.GradScaler(device.type, enabled=False)
                log({'state': 'float16 overflowed 30 batches in a row: float32 from now on (slower)'})
            continue
        streak = 0
        step += 1
        window_tokens += int((x != meta['pad']).sum())
        if args.report_every and step % args.report_every == 0 and step % args.log_every:
            seconds = time.monotonic() - window_started
            log({'train_loss': round(value, 4), 'width': int(width), 'lr': learning_rate, 'tokens_per_second': round(window_tokens / seconds),
                 'gpu_memory_gb': round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == 'cuda' else None,
                 'eta_minutes': round((args.steps - step) * seconds / args.report_every / 60, 1)})
            window_tokens, window_started = 0, time.monotonic()
        if step in snapshots:
            export(net, header, run / f's{step}.npz', metadata(train_loss=value))
        if step % args.log_every == 0 or step == args.steps:
            current = validate()
            if current < best:
                best = current
                export(net, header, run / 'best.npz', metadata(train_loss=value, validation_loss=current, selection='lowest full-validation loss'))
            save_state()
            log({'train_loss': round(value, 4), 'validation_loss': round(current, 4), 'best_validation_loss': round(best, 4),
                 'gradient_norm': round(norm, 4), 'skipped_overflow_batches': skipped})
            window_tokens, window_started = 0, time.monotonic()
    log({'state': 'done', 'best_validation_loss': round(best, 4),
         'next': f'download {", ".join(f"s{s}.npz" for s in sorted(snapshots))} for the Mac tests (training-runs/{run.name}-eval/)'})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('pack', help='on the Mac: tokenize the JSONL with the parent checkpoint\'s tokenizer')
    command.add_argument('--parent', required=True)
    command.add_argument('--data', required=True)
    command.add_argument('--out', required=True)
    command.add_argument('--python-tokenizer', dest='rust_tokenizer', action='store_false')
    command = commands.add_parser('train', help='on Kaggle')
    command.add_argument('--input', default='/kaggle/input')
    command.add_argument('--run', default='/kaggle/working/cide-4-8')
    command.add_argument('--device', default='cuda', help='cuda on Kaggle; cpu or mps only for tests')
    command.add_argument('--steps', type=int, default=6000)
    command.add_argument('--batch', type=int, default=2)
    command.add_argument('--lr', type=float, default=0.00003)
    command.add_argument('--weight-decay', type=float, default=0.01)
    command.add_argument('--seed', type=int, default=42)
    command.add_argument('--group-width', type=int, default=128)
    command.add_argument('--log-every', type=int, default=1000, help='validate and save a resumable checkpoint this often')
    command.add_argument('--report-every', type=int, default=50)
    command.add_argument('--validation-examples', type=int, default=600)
    command.add_argument('--snapshots', default='3000,6000', help='steps whose weights are kept as s<step>.npz')
    command.add_argument('--max-hours', type=float, default=11.0, help='save and stop before Kaggle\'s 12-hour limit')
    command.add_argument('--checkpointing', choices=['auto', 'on', 'off'], default='auto',
                         help='recompute activations: auto turns it on after the first out-of-memory error')
    command.add_argument('--precision', choices=['auto', 'fp16', 'bf16', 'fp32'], default='auto',
                         help='auto: bfloat16 on Ampere or newer, float16 with loss scaling on older GPUs (T4, P100), else float32')
    command.add_argument('--no-check-parent', dest='check_parent', action='store_false')
    command.add_argument('--tokens', default='*-tokens.npz', help='the packed data file to train on (cide-4-9: cide-v18-tokens.npz)')
    args = parser.parse_args()
    if args.command == 'pack':
        pack(args)
    else:
        if min(args.steps, args.batch, args.group_width, args.log_every) <= 0 or not 0 < args.lr < 1:
            parser.error('steps, batch, group width, log interval and learning rate must be positive')
        train(args)


if __name__ == '__main__':
    main()
