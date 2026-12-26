"""Cide on Qwen2.5-Coder: LoRA fine-tuning on Cide's data (data/make_cide_qwen.py), for Kaggle's two T4s.

The base model's weights stay frozen in float16; LoRA matrices (all attention and MLP projections) train in float32
under float16 autocast. The loss covers only Cide's replies (each assistant turn and its <|im_end|>), and logits are
made only at those positions, in chunks that are recomputed during the backward pass, because 4,096 positions x the
151,936-token vocabulary would not fit a T4. One sequence per GPU per micro-step; the gradient is averaged over
`accumulate` sequences per GPU.

    torchrun --nproc_per_node=2 cide_qwen_train.py --data cide-qwen-v1.jsonl --out /kaggle/working/cide-qwen
    python cide_qwen_train.py --data rows.jsonl --model tiny-model-folder --out out --device cpu --limit 8   # smoke test

Writes `adapter/` (PEFT format) at every save and at the end, `metrics.jsonl`, and `done.json`.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Smoke-test on the CPU with a tiny model folder and --limit 8 before using GPU hours.
# - Score the base model with your own test before training. Without that number you cannot tell whether the fine-tune
#   helped.
# - The model copies the style of its training answers. Cide Shell 1 learned one-line tldr answers and its
#   explanations fell from 19/20 to 8/20 even though its validation loss looked fine. Make the answers in your data
#   look like the answers you want.
# - Fine-tuning can remove behaviour you did not train on. Cide Shell 2 lost safety warnings (14/15 to 11/15) because
#   its how-to rows answered risky requests with a bare command. Keep some rows for every behaviour you need to keep.
# - A cheap way to keep the base model's good habits is to let the base model answer your questions, check the answers
#   automatically, and train on the ones that pass (see kaggle/cide_shell/distill.py).
# - --init-adapter continues an earlier adapter. Use a lower learning rate for a short follow-up run (we used 5e-5
#   after 1e-4).
# - Sequences longer than --max-length are dropped and counted in the log. Check the count before trusting the run.

import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def encode(tokenizer, messages, max_length):
    """Token ids and labels (-100 except on assistant replies). The chat template renders a conversation's first k
    turns (plus the reply header) as an exact prefix of the whole, which gives each reply's character span."""
    render = lambda turns, prompt=False: tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=prompt)
    text = render(messages)
    spans = []
    for k, message in enumerate(messages):
        if message['role'] == 'assistant':
            start, end = len(render(messages[:k], True)), len(render(messages[:k + 1]))
            if text[:end] != render(messages[:k + 1]) or not text.startswith(render(messages[:k], True)):
                raise ValueError('chat template is not prefix-stable')
            spans.append((start, end))
    out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, labels = out['input_ids'], []
    for token, (a, b) in zip(ids, out['offset_mapping']):
        labels.append(token if any(s <= a < e for s, e in spans) and b > a else -100)
    if len(ids) > max_length:
        return None
    return ids, labels


class Scorer(torch.nn.Module):
    """The PEFT model's loss on reply positions only. Calling the whole model through this module's forward keeps
    DistributedDataParallel's gradient hooks in place."""

    def __init__(self, peft_model, chunk=1024):
        super().__init__()
        self.peft_model, self.chunk = peft_model, chunk

    def forward(self, ids, labels):
        causal = self.peft_model.get_base_model()
        hidden = causal.model(input_ids=ids).last_hidden_state[0, :-1]
        target = labels[0, 1:]
        keep = target != -100
        hidden, target = hidden[keep], target[keep]
        weight = causal.lm_head.weight

        def piece(h, t):
            return F.cross_entropy((h @ weight.T).float(), t, reduction='sum')
        total = hidden.new_zeros((), dtype=torch.float32)
        for i in range(0, len(target), self.chunk):
            total = total + checkpoint(piece, hidden[i:i + self.chunk], target[i:i + self.chunk], use_reentrant=False)
        return total / max(1, len(target)), len(target)


def load_model(name, rank, alpha, dtype):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation='sdpa')
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation='sdpa')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, target_modules=TARGETS,
                                             task_type='CAUSAL_LM'))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', default='Qwen/Qwen2.5-Coder-1.5B-Instruct')
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=float, default=1.0)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--alpha', type=int, default=64)
    parser.add_argument('--accumulate', type=int, default=16, help='sequences per GPU per optimizer step')
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--save-every', type=int, default=200)
    parser.add_argument('--max-hours', type=float, default=10.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', type=int, default=0, help='smoke test: use this many training rows')
    parser.add_argument('--seed', type=int, default=6060)
    parser.add_argument('--init-adapter', help='a PEFT adapter folder (same rank and alpha) to continue from')
    args = parser.parse_args()

    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1:
        torch.distributed.init_process_group('nccl' if args.device == 'cuda' else 'gloo')
    rank = torch.distributed.get_rank() if world > 1 else 0
    local = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device('cuda', local) if args.device == 'cuda' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    main_rank = rank == 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    say = (lambda *a: print(*a, flush=True)) if main_rank else (lambda *a: None)

    from transformers import AutoTokenizer
    import peft
    import transformers
    say(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
                    'gpus': world, 'device': str(device)}))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding='utf-8').splitlines()]
    train = [r for r in rows if r['split'] == 'train']
    held = [r for r in rows if r['split'] == 'validation']
    if args.limit:
        train, held = train[:args.limit], held[:max(2, args.limit // 4)]
    started = time.time()
    encoded, skipped = [], 0
    for r in train:
        e = encode(tokenizer, r['messages'], args.max_length)
        if e is None:
            skipped += 1
        else:
            encoded.append(e)
    held = [e for e in (encode(tokenizer, r['messages'], args.max_length) for r in held) if e]
    say(f'{len(encoded):,} training and {len(held):,} validation sequences, {skipped} too long, '
        f'{sum(len(e[0]) for e in encoded) / 1e6:.1f}M tokens ({time.time() - started:.0f}s)')

    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    model = load_model(args.model, args.rank, args.alpha, dtype).to(device)
    if args.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        saved = load_file(str(Path(args.init_adapter) / 'adapter_model.safetensors'))
        result = set_peft_model_state_dict(model, saved)
        unexpected = list(getattr(result, 'unexpected_keys', []) or [])
        if unexpected:
            raise SystemExit(f'adapter does not fit: {unexpected[:5]}')
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        if not any(bool(p.detach().abs().sum()) for n, p in model.named_parameters() if 'lora_B' in n):
            raise SystemExit('adapter did not load: every lora_B is still zero')
        say(f'continuing from {args.init_adapter}: {len(saved)} LoRA tensors')
    scorer = Scorer(model)
    net = torch.nn.parallel.DistributedDataParallel(scorer, device_ids=[local] if device.type == 'cuda' else None) if world > 1 else scorer
    trainable = [p for p in model.parameters() if p.requires_grad]
    say(f'trainable LoRA parameters: {sum(p.numel() for p in trainable):,}')
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    autocast = (lambda: torch.autocast('cuda', dtype=torch.float16)) if device.type == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

    rng = random.Random(args.seed)
    order = []
    for _ in range(math.ceil(args.epochs)):
        epoch = list(range(len(encoded)))
        rng.shuffle(epoch)
        order += epoch
    order = order[:int(len(encoded) * args.epochs)]
    per_step = world * args.accumulate
    steps = len(order) // per_step
    say(f'{steps} optimizer steps of {per_step} sequences')

    def rate(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        done = (step - args.warmup) / max(1, steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, done))))

    def evaluate():
        net.eval()
        total = torch.zeros(2, device=device)
        with torch.no_grad():
            for ids, labels in held[rank::world]:
                with autocast():
                    loss, n = net(torch.tensor([ids], device=device), torch.tensor([labels], device=device))
                total += torch.tensor([loss.item() * n, n], device=device)
        if world > 1:
            torch.distributed.all_reduce(total)
        net.train()
        return (total[0] / total[1].clamp(min=1)).item()

    def save(name):
        if main_rank:
            folder = out / name
            model.save_pretrained(str(folder))
            tokenizer.save_pretrained(str(folder))
            say(f'saved {folder}')

    log = (out / 'metrics.jsonl').open('a') if main_rank else None
    first = evaluate()
    say(json.dumps({'step': 0, 'validation_loss': round(first, 4)}))
    if log:
        log.write(json.dumps({'step': 0, 'validation_loss': first}) + '\n')
    net.train()
    window, tokens, stop = time.time(), 0, torch.zeros(1, device=device)
    step = 0
    for step in range(steps):
        for group in opt.param_groups:
            group['lr'] = rate(step)
        losses = []
        batch = order[step * per_step:(step + 1) * per_step][rank::world]
        for i, index in enumerate(batch):
            ids, labels = encoded[index]
            sync = i == len(batch) - 1 or world == 1
            context = net.no_sync() if (world > 1 and not sync) else torch.enable_grad()
            with context:
                with autocast():
                    loss, n = net(torch.tensor([ids], device=device), torch.tensor([labels], device=device))
                scaler.scale(loss / len(batch)).backward()
            losses.append(loss.item())
            tokens += len(ids)
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        record = {'step': step + 1, 'loss': round(sum(losses) / len(losses), 4), 'lr': f'{rate(step):.2e}',
                  'grad_norm': round(float(norm), 3), 'tokens_per_second': round(tokens * world / (time.time() - window)),
                  'hours': round((time.time() - started) / 3600, 2)}
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            record['validation_loss'] = round(evaluate(), 4)
        if main_rank and ((step + 1) % 10 == 0 or 'validation_loss' in record):
            say(json.dumps(record))
            log.write(json.dumps(record) + '\n')
            log.flush()
            window, tokens = time.time(), 0
        if (step + 1) % args.save_every == 0:
            save('adapter')
        stop.fill_(float(time.time() - started > args.max_hours * 3600))
        if world > 1:
            torch.distributed.broadcast(stop, 0)
        if stop.item():
            say(f'time is up after step {step + 1}')
            break
    save('adapter')
    if main_rank:
        (out / 'done.json').write_text(json.dumps({'steps': step + 1, 'of': steps, 'rows': len(encoded),
                                                   'hours': round((time.time() - started) / 3600, 2), 'args': vars(args)}, indent=1))
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
