"""Teach the Aspectus question model printed arithmetic, from reading numbers up to solving simple sums.

See kaggle/aspectus/MATH.md for the curriculum, splits and the Kaggle kernel.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Keep some of the parent's old task in the mix (10% of sampling weight here is VQA v2 photo questions). Training on
#   the new task alone makes the model forget the old one.
# - Group splits by the underlying problem. Paraphrases and re-renders of one expression stay together, and so do
#   reversed operands like 3+4 and 4+3.
# - Teach in stages: reading the numbers first, then solving. The model cannot solve what it cannot read.
# - Balance the operation types when sampling. Otherwise the easiest category takes over.

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from kani_aspectus import Aspectus, mlx_weights, read_safetensors, save_safetensors
from tokenizer import from_dict
from train_vqa import Questions, answer_loss, autocast, evaluate, require_finite, training_precision
from vqa_data import QUESTION_FORMAT, pack
from math_data import eval_rows, sampling_weights


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Math training requires Kaggle GPU; do not train on this Mac')
    torch.set_num_threads(4)
    torch.manual_seed(26813)
    random.seed(26813)
    device = torch.device('cuda')
    precision = training_precision(device)
    config = json.loads((args.parent / 'config.json').read_text())
    config['question_format'] = QUESTION_FORMAT
    classes = json.loads((args.parent / 'classes.json').read_text())
    tokenizer_json = json.loads(args.tokenizer.read_text())
    tokenizer = from_dict(tokenizer_json)
    rows = [json.loads(line) for line in (args.data / 'index.jsonl').read_text().splitlines()]
    for row in rows:
        pack(tokenizer, row['question'], row['answer'], config['max_tokens'])
    groups = {split: {r['group'] for r in rows if r['split'] == split} for split in ('train', 'validation', 'test')}
    if any(groups[a] & groups[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('Math expression groups overlap between splits')
    val_rows, test_rows = eval_rows(rows, 'validation', 8), eval_rows(rows, 'test', 16)
    train_rows = [r for r in rows if r['split'] == 'train']
    if not train_rows or not val_rows or not test_rows:
        raise ValueError('Training, validation and test expression groups are required')
    replay = [json.loads(line) for line in (args.replay / 'index.jsonl').read_text().splitlines()]
    replay = [r for r in replay if r['split'] == 'train' and r['source'] == 'VQAv2']
    random.shuffle(replay)
    replay_count = 0
    for row in replay[:8000]:
        try:
            pack(tokenizer, row['question'], row['answer'], config['max_tokens'])
        except ValueError:
            continue
        train_rows.append(dict(row, image=str((args.replay / row['image']).resolve()), replay=True))
        replay_count += 1
    if not replay_count:
        raise ValueError('Photo-question replay data is missing')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in [('config.json', config), ('classes.json', classes), ('tokenizer.json', tokenizer_json)]:
        (args.out / name).write_text(json.dumps(value))
    index_sha = hashlib.sha256((args.data / 'index.jsonl').read_bytes()).hexdigest()
    summary = dict(train_rows=len(train_rows), validation=len(val_rows), test=len(test_rows),
                   training_categories=dict(Counter(r['category'] for r in train_rows)),
                   math_index_sha256=index_sha, parent=str(args.parent), released=False)
    (args.out / 'data-summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(phase='dataset_ready', **summary)), flush=True)
    model = Aspectus(config, tokenizer.vocab_size, len(classes['names']))
    arrays = read_safetensors(args.parent / 'latest.safetensors')
    state = {k: torch.from_numpy(v.transpose(0, 3, 1, 2).copy() if v.ndim == 4 else v.copy()) for k, v in arrays.items()}
    model.load_state_dict(state, strict=True)
    del arrays, state
    gc.collect()
    model.vqa_style = config['styles'].index('caption')
    model.to(device)
    for p in model.label_head.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=.01)
    dataset = Questions(args.data, train_rows, tokenizer, config)
    validation = DataLoader(Questions(args.data, val_rows, tokenizer, config), batch_size=args.batch)
    testing = DataLoader(Questions(args.data, test_rows, tokenizer, config), batch_size=args.batch)
    started, step, best = time.monotonic(), 0, float('inf')

    def metrics(loader, examples, full=True):
        value = evaluate(model, loader, examples, args.data, tokenizer, config, device, full=full, precision=precision)
        require_finite(value['validation_loss'], args.out, 'validation loss', step, args.steps)
        return value

    def save_checkpoint():
        target = args.out / 'checkpoint.pt'
        temp = target.with_suffix('.writing')
        torch.save(dict(net=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                        config=config, math_index_sha256=index_sha, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate(),
                        training=dict(lr=args.lr, batch=args.batch, accumulate=args.accumulate)), temp)
        temp.replace(target)

    print(json.dumps(dict(phase='baseline_start', precision=precision, examples=len(val_rows))), flush=True)
    baseline = metrics(validation, val_rows)
    best = baseline['validation_loss']
    (args.out / 'baseline.json').write_text(json.dumps(baseline, indent=2))
    print(json.dumps(dict(phase='baseline', precision=precision, **baseline)), flush=True)
    training_started = time.monotonic()
    stage, iterator = None, None
    try:
        for step in range(1, args.steps + 1):
            next_stage = 'reading' if step <= args.steps // 5 else 'solving'
            if next_stage != stage:
                stage = next_stage
                sampler = WeightedRandomSampler(sampling_weights(train_rows, stage), len(train_rows), replacement=True)
                loader = DataLoader(dataset, sampler=sampler, batch_size=args.batch, num_workers=0)
                iterator = iter(loader)
                print(json.dumps(dict(phase='curriculum', stage=stage, step=step)), flush=True)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            rate = args.lr * min(step / 100, 1.) * (.1 + .9 * (1 + math.cos(math.pi * step / args.steps)) / 2)
            for group in optimizer.param_groups:
                group['lr'] = rate
            value = 0.
            for _ in range(args.accumulate):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                with autocast(device, precision):
                    loss = answer_loss(model, batch, device)
                require_finite(loss.detach(), args.out, 'answer loss', step, args.steps)
                value += float(loss.detach()) / args.accumulate
                (loss / args.accumulate).backward()
            require_finite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.), args.out, 'gradient norm', step, args.steps)
            optimizer.step()
            if step == 1 or step % 20 == 0:
                elapsed = time.monotonic() - started
                status = dict(state='training', step=step, total_steps=args.steps, stage=stage, loss=value,
                              elapsed_hours=elapsed / 3600,
                              estimated_hours_remaining=(args.steps-step) * (time.monotonic()-training_started) / step / 3600,
                              released=False)
                (args.out / 'status.json').write_text(json.dumps(status))
                print(json.dumps(status), flush=True)
            if step == 1 or step % 100 == 0:
                save_checkpoint()
            timed_out = time.monotonic() - started >= args.hours * 3600 - 900
            if step % 500 == 0 or step == args.steps or timed_out:
                score = metrics(validation, val_rows)
                print(json.dumps(dict(phase='validation', step=step, **score)), flush=True)
                if score['validation_loss'] < best:
                    best = score['validation_loss']
                    save_safetensors(args.out / 'best.safetensors', mlx_weights(model))
                if timed_out:
                    break
        save_checkpoint()
        save_safetensors(args.out / 'latest.safetensors', mlx_weights(model))
        final = metrics(testing, test_rows)
        scores = final['categories']
        ready = all(scores.get(key, 0) >= .9 for key in ['read-number', 'read-operand', 'read-expression',
                    'solve-add', 'solve-subtract', 'solve-multiply', 'solve-divide'])
        status = dict(state='complete' if step == args.steps else 'time_limit', step=step, total_steps=args.steps,
                      released=False, synthetic_math_gate_passed=ready, test=final,
                      limitations='Synthetic printed arithmetic only; real uploaded worksheet review required before release')
        (args.out / 'evaluation.json').write_text(json.dumps(dict(baseline=baseline, test=final), indent=2))
        (args.out / 'status.json').write_text(json.dumps(status, indent=2))
        print(json.dumps(status), flush=True)
    except Exception as error:
        (args.out / 'status.json').write_text(json.dumps(dict(state='failed', step=step, total_steps=args.steps,
                                                            error=str(error), released=False)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['parent', 'tokenizer', 'data', 'replay', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--accumulate', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--hours', type=float, default=8.5)
    train(parser.parse_args())
