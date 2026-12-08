"""Cide on Qwen v2: more terminal commands for macOS, Linux and Windows (PowerShell) (data/cide-qwen-v2.jsonl).

Cide-Qwen v1 met only about 1,000 of the 11,000 command rows of data/commands-v1.jsonl (it took 20% of them through
cide-v19) and scored 61/72 on kelus.commands_eval. v2 continues from v1's LoRA adapter on:
  - every train row of commands-v1 (hand-written tasks on all three systems, tldr-pages, PowerShell-Docs examples,
    translations between systems),
  - a replay of 9,000 of v1's own training rows (websites, React, Kel, Python, contracts, ...) and all identity rows,
    so what v1 learned stays.
Validation (loss only) is v1's validation split, which neither version trains on. Held out exactly as v1: rows asking an
eval's request (every quoted string in kelus/*_eval.py, site-kinds held-out asks, react_eval prompts, any non-train row
of the sources) are dropped.

    python3 -I data/make_cide_qwen_v2.py      # writes data/cide-qwen-v2.jsonl (needs data/cide-qwen-v1.jsonl)
"""
import collections
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_cide_qwen import SYSTEM, read  # noqa: E402
from make_cide_v19 import eval_strings, held_out_requests, norm, react_cases, words  # noqa: E402

OUT = ROOT / 'data' / 'cide-qwen-v2.jsonl'
REPLAY = 9_000


def key(messages):
    return json.dumps([m for m in messages if m['role'] != 'system'], ensure_ascii=False, sort_keys=True)


def build(seed=6061):
    rng = random.Random(seed)
    v1 = read('cide-qwen-v1.jsonl')
    commands = read('commands-v1.jsonl')
    held_words = held_out_requests() | {' '.join(words(c['prompt'])) for c in react_cases()}
    held_words |= {' '.join(words(m['content'])) for r in commands if r.get('split') != 'train'
                   for m in r['messages'] if m['role'] == 'user'}
    held_exact = eval_strings()

    def banned(r):
        return any(m['role'] == 'user' and (' '.join(words(m['content'])) in held_words or norm(m['content']) in held_exact)
                   for m in r['messages'])

    validation = [r for r in v1 if r['split'] == 'validation']
    taken = {key(r['messages']) for r in validation}  # never train on v1's validation rows
    rows, counts, dropped = [], collections.Counter(), collections.Counter()

    def add(r, part):
        k = key(r['messages'])
        if k in taken:
            dropped[part + ' duplicate or validation'] += 1
        elif banned(r):
            dropped[part + ' held-out'] += 1
        else:
            taken.add(k)
            messages = [m for m in r['messages'] if m['role'] != 'system']
            rows.append({'part': part, 'split': 'train', 'messages': [{'role': 'system', 'content': SYSTEM}, *messages]})
            counts[part] += 1

    for r in commands:
        if r.get('split') == 'train':
            add(r, f"commands-{r.get('system', '?')}")
    others = [r for r in v1 if r['split'] == 'train' and r.get('part') not in ('commands-v1', 'identity')]
    for r in rng.sample(others, min(REPLAY, len(others))):
        add(r, 'replay-' + r.get('part', '?'))
    for r in v1:
        if r['split'] == 'train' and r.get('part') == 'identity':
            add(r, 'identity')
    rng.shuffle(rows)
    with OUT.open('w', encoding='utf-8') as out:
        for r in rows + validation:
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(rows):,} training rows + {len(validation):,} loss-only validation -> {OUT}')
    replay = sum(n for p, n in counts.items() if p.startswith('replay-'))
    for part, n in counts.most_common():
        if not part.startswith('replay-'):
            print(f'  {part:24} {n:6,}')
    print(f'  {"replay (v1 rows)":24} {replay:6,}')
    for why, n in dropped.most_common():
        print(f'  dropped {why}: {n:,}')


if __name__ == '__main__':
    build()
