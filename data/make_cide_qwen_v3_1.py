"""Cide on Qwen v3.1: more kinds of game, and a bigger replay of what v3 forgot (data/cide-qwen-v3-1.jsonl).

v3 (games from data/make_games.py) reached games 14/24, but wrote one of its eight trained kinds when asked for a new
kind (new 1/8), and slipped on commands (67 -> 63/72), React (36 -> 34/48), big pages (8 -> 7/8) and follow-ups
(12 -> 10/24). v3.1 continues from v3's adapter on:
  - every train row of data/games-v2.jsonl (data/make_games_v2.py: stacker, memory cards, maze, pattern pads, mini golf,
    sky climber; none of them a game_eval "new" kind),
  - a replay of 1,000 games-v1 rows (the eight v3 kinds),
  - a replay aimed at v3's losses: 5,500 terminal-command rows (v2), every React, follow-up and big-page row of v1
    (big pages capped at 900, they are long), and 3,000 other v1 rows (websites, Kel, Python, ...), plus identity.
Validation (loss only): v2's validation split + both games validation splits; none are trained on. Rows asking any
eval's request (kelus/*_eval.py strings, react_eval prompts, game_eval requests) are dropped, as before.

    python3 -I data/make_cide_qwen_v3_1.py   # needs cide-qwen-v1.jsonl, cide-qwen-v2.jsonl, games-v1.jsonl, games-v2.jsonl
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

OUT = ROOT / 'data' / 'cide-qwen-v3-1.jsonl'
GAMES_V1 = 1_000
COMMANDS = 5_500
BIG = 900
OTHER = 3_000
FOCUS = {'react': ('react-v1',), 'followups': ('web-followups', 'cide-followups-v1'),
         'big': ('websites-big-v1', 'websites-big-v2', 'web-big')}


def key(messages):
    return json.dumps([m for m in messages if m['role'] != 'system'], ensure_ascii=False, sort_keys=True)


def build(seed=6063):
    rng = random.Random(seed)
    v1, v2 = read('cide-qwen-v1.jsonl'), read('cide-qwen-v2.jsonl')
    games1, games2 = read('games-v1.jsonl'), read('games-v2.jsonl')
    held_words = held_out_requests() | {' '.join(words(c['prompt'])) for c in react_cases()}
    held_exact = eval_strings()
    held_games = game_requests()

    def banned(r):
        return any(m['role'] == 'user' and (' '.join(words(m['content'])) in held_words or norm(m['content']) in held_exact
                                            or game_normal(m['content']) in held_games)
                   for m in r['messages'])

    validation = [r for r in v2 if r['split'] == 'validation']
    for name, games in (('games', games1), ('games-v2', games2)):
        validation += [{'part': name, 'split': 'validation', 'messages': [{'role': 'system', 'content': SYSTEM}, *r['messages']]}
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

    for r in games2:
        if r['split'] == 'train':
            add(r, 'games2-' + r['kind'])
    for r in rng.sample([r for r in games1 if r['split'] == 'train'], GAMES_V1):
        add(r, 'games1-' + r['kind'])
    commands = [r for r in v2 if r['split'] == 'train' and str(r.get('part', '')).startswith('commands')]
    for r in rng.sample(commands, min(COMMANDS, len(commands))):
        add(r, 'replay-' + r['part'])
    v1_train = [r for r in v1 if r['split'] == 'train' and r.get('part') not in ('identity', 'commands-v1')]
    focus_parts = {part for parts in FOCUS.values() for part in parts}
    for group, parts in FOCUS.items():
        pool = [r for r in v1_train if r.get('part') in parts]
        if group == 'big':
            pool = rng.sample(pool, min(BIG, len(pool)))
        for r in pool:
            add(r, 'focus-' + r['part'])
    others = [r for r in v1_train if r.get('part') not in focus_parts]
    for r in rng.sample(others, min(OTHER, len(others))):
        add(r, 'replay-' + r.get('part', '?'))
    for r in v2:
        if r['split'] == 'train' and r.get('part') == 'identity':
            add(r, 'identity')
    rng.shuffle(rows)
    with OUT.open('w', encoding='utf-8') as out:
        for r in rows + validation:
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
    characters = sum(len(m['content']) for r in rows for m in r['messages'] if m['role'] != 'system')
    print(f'{len(rows):,} training rows + {len(validation):,} loss-only validation -> {OUT} (~{characters / 3.3e6:.1f}M tokens)')
    groups = collections.Counter()
    for part, n in counts.items():
        groups[part.split('-')[0] if part.startswith(('games1', 'games2', 'focus')) else
               'replay commands' if part.startswith('replay-commands') else 'replay other' if part.startswith('replay-') else part] += n
    for part, n in groups.most_common():
        print(f'  {part:24} {n:6,}')
    for part in sorted(p for p in counts if p.startswith('focus')):
        print(f'    {part:30} {counts[part]:6,}')
    for why, n in dropped.most_common():
        print(f'  dropped {why}: {n:,}')


if __name__ == '__main__':
    build()
