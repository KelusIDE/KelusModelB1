"""Cide on Qwen v3: canvas arcade games (data/cide-qwen-v3.jsonl).

Continues from v2's LoRA adapter (v1 + every terminal-command row) on:
  - every train row of data/games-v1.jsonl (data/make_games.py: snake, paddle duel, brick breaker, flap-through-gaps,
    space shooter, dodge, catch and platform games, each one complete HTML file, browser-checked),
  - a replay of 7,000 of v2's own training rows (commands, websites, React, Kel, Python, ...) and all identity rows,
    so v1 and v2 skills stay.
Validation (loss only): v1's validation split + the games validation rows; none are trained on. Held out as before:
rows asking an eval's request (every quoted string in kelus/*_eval.py, now with kelus/game_eval.py) are dropped.

    python3 -I data/make_cide_qwen_v3.py      # writes data/cide-qwen-v3.jsonl (needs cide-qwen-v2.jsonl, games-v1.jsonl)
"""
import collections
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
sys.path.insert(0, str(ROOT))
from make_cide_qwen import SYSTEM, read  # noqa: E402
from make_cide_v19 import eval_strings, held_out_requests, norm, react_cases, words  # noqa: E402
from kelus.game_eval import normal as game_normal, requests as game_requests  # noqa: E402

OUT = ROOT / 'data' / 'cide-qwen-v3.jsonl'
REPLAY = 7_000


def key(messages):
    return json.dumps([m for m in messages if m['role'] != 'system'], ensure_ascii=False, sort_keys=True)


def build(seed=6062):
    rng = random.Random(seed)
    v2 = read('cide-qwen-v2.jsonl')
    games = read('games-v1.jsonl')
    held_words = held_out_requests() | {' '.join(words(c['prompt'])) for c in react_cases()}
    held_exact = eval_strings()
    held_games = game_requests()

    def banned(r):
        return any(m['role'] == 'user' and (' '.join(words(m['content'])) in held_words or norm(m['content']) in held_exact
                                            or game_normal(m['content']) in held_games)
                   for m in r['messages'])

    validation = [r for r in v2 if r['split'] == 'validation']
    validation += [{'part': 'games', 'split': 'validation', 'messages': [{'role': 'system', 'content': SYSTEM}, *r['messages']]}
                   for r in games if r['split'] == 'validation']
    taken = {key(r['messages']) for r in validation}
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

    for r in games:
        if r['split'] == 'train':
            add(r, 'games-' + r['kind'])
    others = [r for r in v2 if r['split'] == 'train' and r.get('part') != 'identity']
    for r in rng.sample(others, min(REPLAY, len(others))):
        add(r, 'replay-' + r.get('part', '?'))
    for r in v2:
        if r['split'] == 'train' and r.get('part') == 'identity':
            add(r, 'identity')
    rng.shuffle(rows)
    with OUT.open('w', encoding='utf-8') as out:
        for r in rows + validation:
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(rows):,} training rows + {len(validation):,} loss-only validation -> {OUT}')
    groups = collections.Counter()
    for part, n in counts.items():
        groups['games' if part.startswith('games-') else 'replay commands' if part.startswith('replay-commands')
               else 'replay other' if part.startswith('replay-') else part] += n
    for part, n in groups.most_common():
        print(f'  {part:24} {n:6,}')
    for why, n in dropped.most_common():
        print(f'  dropped {why}: {n:,}')


if __name__ == '__main__':
    build()
