"""cide-v20: Cide 5.1's top-up data (2026-11-19).

Cide 5 (cide-v19, from the 306M base) passed Python quality 92/120 but built generic pages: a request for a stopwatch got
a contact form, so websites@4k fell to 2/8 and big pages to 1/8 (Cide 4.5: 6/8 and 5/8). cide-v19 never had
data/websites-v1.jsonl, the feature-site rows that Cide 3 (and so Cide 4.5) learned "add a cart / tabs / modal" from.
Cide 5.1 continues from Cide 5 s20000 on:

  websites   8,000 train rows of websites-v1 (one page, the asked features wired) and 2,000 of websites-big-v1
  replay     20% of every cide-v19 part (about 16,000 rows), so Python, contracts, Kel, React, commands etc. stay

Same held-out rules as cide-v19 (make_cide_v19.build): no user turn may match a validation row of any file used,
make_cide_v13.held_out_requests(), kelus.react_eval's asks, or a quoted string in kelus/*_eval.py.
Validation = websites-v1, websites-big-v1 and cide-v19 validation rows.

    .venv/bin/python -I data/make_cide_v20.py
"""
import collections
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'data'))
from make_cide_v13 import held_out_requests, words  # noqa: E402
from make_cide_v19 import eval_strings, norm, read  # noqa: E402
from kelus.react_eval import cases as react_cases  # noqa: E402

NEW = [('websites-v1.jsonl', 8_000), ('websites-big-v1.jsonl', 2_000)]
REPLAY, SHARE = 'cide-v19.jsonl', 0.20


def build(seed=5151):
    rng = random.Random(seed)
    files = {name: read(name) for name in [name for name, _ in NEW] + [REPLAY]}
    held_words = held_out_requests() | {' '.join(words(c['prompt'])) for c in react_cases()}
    for rows in files.values():
        held_words |= {' '.join(words(r['messages'][0]['content'])) for r in rows if r.get('split') != 'train'}
    held_exact = eval_strings()

    def banned(r):
        return any(m['role'] == 'user' and (' '.join(words(m['content'])) in held_words or norm(m['content']) in held_exact)
                   for m in r['messages'])

    plan = [(name, None, want) for name, want in NEW]
    by_part = collections.defaultdict(list)
    for r in files[REPLAY]:
        if r.get('split') == 'train':
            by_part[r['part']].append(r)
    plan += [(REPLAY, part, max(1, round(len(rows) * SHARE))) for part, rows in sorted(by_part.items())]

    taken, train, dropped, counts = set(), [], collections.Counter(), collections.Counter()
    for name, part, want in plan:
        pool = [r for r in files[name] if r.get('split') == 'train' and (part is None or r.get('part') == part)]
        rng.shuffle(pool)
        label = f"{name.removesuffix('.jsonl')}/{part or 'all'}"
        for r in pool:
            if counts[label] >= want:
                break
            key = json.dumps(r['messages'], ensure_ascii=False, sort_keys=True)
            if key in taken:
                dropped[label + ' duplicate'] += 1
                continue
            if banned(r):
                dropped[label + ' held-out'] += 1
                continue
            taken.add(key)
            train.append({**r, 'split': 'train', 'part': r.get('part') or name.removesuffix('.jsonl')})
            counts[label] += 1
    rng.shuffle(train)
    validation, seen = [], set()
    for name, rows in files.items():
        for r in rows:
            key = json.dumps(r['messages'], ensure_ascii=False, sort_keys=True)
            if r.get('split') != 'train' and key not in seen and key not in taken:
                seen.add(key)
                validation.append({**r, 'split': 'validation', 'part': r.get('part') or name.removesuffix('.jsonl')})
    return train + validation, counts, dropped


if __name__ == '__main__':
    rows, counts, dropped = build()
    destination = ROOT / 'data/cide-v20.jsonl'
    line = lambda r: json.dumps(r, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + '\n'
    destination.write_text(''.join(line(r) for r in rows), encoding='utf-8')
    train = [r for r in rows if r['split'] == 'train']
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train):,} validation')
    print(json.dumps(dict(counts), indent=1))
    print('dropped:', json.dumps(dict(dropped)))
