"""Chat-tune Kani 2B with LoRA on Apple MPS or CUDA, including Kaggle.

The 2.02B base stays frozen (bf16 on supported GPUs, float32 otherwise); small rank-r adapters learn the chat
format Otter 4.13 chat uses (BOS, USER question, ASSISTANT reply, EOS) from data/instruct-v21.jsonl (Otter 4.13 chat's
mix: smol-smoltalk, OpenAssistant, Dolly, hand-written Kani rows). The model's own name in that data is changed from
"Otter 4.13" to "Kani 2B". Loss is on the replies only. The adapters are saved every --save-every steps, so stopping
early leaves a recovery file; chat.py --lora merges them into the weights. Evaluate before releasing it.

    python kaggle/kani_2b/chat_tune.py --model training-runs/kani-2b/preview --out training-runs/kani-2b/chat-lora
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Start with --steps 50 --minutes 10 to check memory and speed on your machine, then run the full job.
# - If memory runs out, lower --max-tokens first, then add --checkpointing. Conversations go through one at a time, so
#   --accum changes the effective batch but not the memory use.
# - Adapters are saved every --save-every steps, so a stopped run still leaves something to test.
# - Change the model's name in the data (this script turns "Otter 4.13" into "Kani 2B") so it introduces itself
#   correctly.
# - Chat with the result (chat.py --lora) and run your tests before you share it. A few minutes of reading replies
#   shows problems that the validation loss hides.

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kani_advanced as ka  # noqa: E402

TARGETS = ('q', 'k', 'v', 'projection', 'up', 'down')


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale


def add_lora(net, rank, alpha):
    net.requires_grad_(False)
    for block in net.blocks:
        for name in TARGETS:
            setattr(block, name, LoRA(getattr(block, name), rank, alpha))
    return [p for p in net.parameters() if p.requires_grad]


def lora_state(net):
    return {f'blocks.{i}.{name}.{part}': getattr(getattr(block, name), part).detach().float().cpu().contiguous()
            for i, block in enumerate(net.blocks) for name in TARGETS for part in ('a', 'b')}


def merge_lora(net, path):
    """Adds a saved adapter into the plain (un-wrapped) model's weights."""
    state = load_file(path)
    scale = float(json.loads(Path(path).with_suffix('.json').read_text())['alpha']) / json.loads(Path(path).with_suffix('.json').read_text())['rank']
    with torch.no_grad():
        for i, block in enumerate(net.blocks):
            for name in TARGETS:
                layer = getattr(block, name)
                a, b = state[f'blocks.{i}.{name}.a'], state[f'blocks.{i}.{name}.b']
                layer.weight.copy_((layer.weight.float() + scale * (b.to(layer.weight.device) @ a.to(layer.weight.device))).to(layer.weight.dtype))


def rename(text):
    return text.replace('Kani Otter 4.13', 'Kani 2B').replace('Otter 4.13', 'Kani 2B')


def encode(record, tokenizer, limit):
    tokens, mask, expected = [ka.BOS], [False], 'user'
    complete = 1
    for message in record['messages']:
        if message.get('role') != expected:
            return None
        content = tokenizer.encode(rename(message.get('content') or ''))
        if expected == 'user':
            tokens += [ka.USER] + content
            mask += [False] * (len(content) + 1)
        else:
            tokens += [ka.ASSISTANT] + content + [ka.EOS]
            mask += [False] + [True] * (len(content) + 1)
            if len(tokens) > limit + 1:
                break
            complete = len(tokens)
        expected = 'assistant' if expected == 'user' else 'user'
    # Never train on a cut-off answer or an unfinished user turn.
    tokens, mask = tokens[:complete], mask[:complete]
    return (tokens, mask) if sum(mask[1:]) >= 4 else None


def split_records(records):
    def key(record):
        # Keep every occurrence of a held-out opening question out of training,
        # even when its answer or later conversation turns differ.
        question = record['messages'][0]['content'] if record.get('messages') else ''
        return hashlib.sha256(rename(question).strip().casefold().encode()).hexdigest()

    held = [r for r in records if r.get('split') == 'validation']
    reserved, seen, train = {key(r) for r in held}, set(), []
    for record in records:
        if record.get('split') != 'train' or key(record) in reserved:
            continue
        digest = hashlib.sha256(json.dumps(record['messages'], sort_keys=True).encode()).hexdigest()
        if digest not in seen:
            train.append(record)
            seen.add(digest)
    return train, held


def load_model(folder, device, dtype, checkpointing=False):
    """Read the existing weights directly; never duplicate a 2B checkpoint on disk."""
    folder = Path(folder)
    if (folder / 'model.safetensors').exists():
        config = json.loads((folder / 'config.json').read_text())
        state = load_file(folder / 'model.safetensors')
    else:
        checkpoint = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
        config, state = checkpoint['settings'], checkpoint['net']
    with torch.device('meta'):
        net = ka.Kani(state['token.weight'].shape[0], config['width'], config['layers'], config['heads'],
                      config['context'], checkpointing=checkpointing)
    net.load_state_dict(state, assign=True)
    return net.to(device=device, dtype=dtype)


def loss_of(net, example, device):
    tokens, mask = example
    ids = torch.tensor(tokens, device=device)
    logits = net(ids[None, :-1])[0].float()
    keep = torch.tensor(mask[1:], device=device)
    return F.cross_entropy(logits[keep], ids[1:][keep])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='training-runs/kani-2b/preview')
    p.add_argument('--data', default='data/instruct-v21.jsonl')
    p.add_argument('--out', default='training-runs/kani-2b/chat-lora')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=float, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--accum', type=int, default=4, help='conversations per optimizer step')
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--minutes', type=float, default=120, help='save and stop after this long')
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--validation', type=int, default=48)
    p.add_argument('--checkpointing', action='store_true', help='recompute activations to save memory')
    p.add_argument('--tokenizer', help='tokenizer path when reading a Kaggle checkpoint directory')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if min(a.steps, a.accum, a.save_every, a.validation, a.rank) < 1 or a.minutes <= 0:
        p.error('steps, accum, save-every, validation, rank and minutes must be positive')
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer_path = Path(a.tokenizer) if a.tokenizer else Path(a.model) / 'kani_tokenizer.json'
    tokenizer = ka.Tokenizer.load(tokenizer_path)
    with open(a.data) as data:
        records = [json.loads(line) for line in data]
    train, held = split_records(records)
    rng.shuffle(train)
    rng.shuffle(held)
    validation = [e for e in (encode(r, tokenizer, a.max_tokens) for r in held[:a.validation * 2]) if e][:a.validation]
    train = [e for e in (encode(r, tokenizer, a.max_tokens) for r in train) if e]
    if not train or not validation:
        raise ValueError('Need nonempty training and validation examples after filtering')
    print(f'{len(train):,} training conversations, {len(validation)} validation', flush=True)

    started = time.time()
    # T4 has no native bf16. Float32 avoids fp16 overflow for these own-model weights.
    dtype = (torch.bfloat16 if device == 'mps' or (device == 'cuda' and torch.cuda.is_bf16_supported())
             else torch.float32)
    net = load_model(a.model, device, dtype, a.checkpointing)
    if net.token.num_embeddings != tokenizer.vocab_size or a.max_tokens > net.context:
        raise ValueError('Tokenizer vocabulary or requested context does not match the base model')
    params = add_lora(net, a.rank, a.alpha)
    for p_ in params:
        p_.data = p_.data.float()
    print(f'loaded in {time.time() - started:.0f} s; {sum(p_.numel() for p_ in params):,} adapter parameters on {device}', flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def rate(step):
        warm = 30
        if step < warm:
            return a.lr * (step + 1) / warm
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, a.steps - warm)))))

    @torch.no_grad()
    def validate():
        net.eval()
        value = sum(float(loss_of(net, e, device)) for e in validation) / len(validation)
        if not math.isfinite(value):
            raise RuntimeError('Nonfinite validation loss; leaving the previous adapter intact')
        net.train()
        return value

    def save(step, val):
        save_file(lora_state(net), out / 'lora.tmp.safetensors')
        (out / 'lora.tmp.safetensors').replace(out / 'lora.safetensors')
        (out / 'lora.tmp.json').write_text(json.dumps({'rank': a.rank, 'alpha': a.alpha, 'targets': TARGETS, 'step': step,
                                                    'validation_loss': val, 'lr': a.lr, 'accum': a.accum,
                                                    'max_tokens': a.max_tokens, 'data': Path(a.data).name,
                                                    'base_parameters': sum(p.numel() for p in net.parameters()) - sum(p.numel() for p in params),
                                                    'train_examples': len(train), 'validation_examples': len(validation)}, indent=1))
        (out / 'lora.tmp.json').replace(out / 'lora.json')

    baseline_val = val = validate()
    print(json.dumps({'step': 0, 'validation_loss': round(val, 4)}), flush=True)
    log = open(out / 'log.jsonl', 'a')
    stream, step, window, tokens_done, began = iter(train), 0, [], 0, time.time()
    best_val = val
    net.train()
    while step < a.steps and time.time() - began < a.minutes * 60:
        for group in opt.param_groups:
            group['lr'] = rate(step)
        total = 0.0
        for _ in range(a.accum):
            try:
                example = next(stream)
            except StopIteration:
                rng.shuffle(train)
                stream = iter(train)
                example = next(stream)
            loss = loss_of(net, example, device)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite answer loss; leaving the previous adapter intact')
            (loss / a.accum).backward()
            total += float(loss.detach()) / a.accum
            tokens_done += len(example[0])
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        window.append(total)
        if step == 1 or step % 10 == 0 or step % a.save_every == 0:
            row = {'step': step, 'loss': round(sum(window) / len(window), 4), 'lr': rate(step),
                   'tokens_per_s': round(tokens_done / (time.time() - began)), 'minutes': round((time.time() - began) / 60, 1)}
            window = []
            if step == 1 or step % a.save_every == 0:
                row['validation_loss'] = round(val := validate(), 4)
                save(step, val)
                if val < best_val:
                    best_val = val
                    save_file(lora_state(net), out / 'best.tmp.safetensors')
                    (out / 'best.tmp.safetensors').replace(out / 'best.safetensors')
                    (out / 'best.json').write_text((out / 'lora.json').read_text())
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n')
            log.flush()
            (out / 'status.json').write_text(json.dumps({**row, 'state': 'training', 'total_steps': a.steps}))
    log.close()
    val = validate()
    save(step, val)
    if val < best_val:
        save_file(lora_state(net), out / 'best.tmp.safetensors')
        (out / 'best.tmp.safetensors').replace(out / 'best.safetensors')
        (out / 'best.json').write_text((out / 'lora.json').read_text())
    print(json.dumps({'done': step, 'validation_loss': round(val, 4), 'minutes': round((time.time() - began) / 60, 1)}), flush=True)
    (out / 'status.json').write_text(json.dumps({'state': 'complete' if step == a.steps else 'time_limit',
                                               'step': step, 'total_steps': a.steps, 'validation_loss': val,
                                               'baseline_validation_loss': baseline_val, 'best_validation_loss': min(best_val, val)}))


if __name__ == '__main__':
    main()
