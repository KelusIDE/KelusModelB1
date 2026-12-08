"""cide-v16: Cide 4.7's training data (2026-11-08): websites for many more kinds of sites, on top of Cide 4.5.

The user asked Cide 4.5 for "a SaaS website" and got a sign-up form (data/make_site_kinds.py explains why). This stage
adds all 7,000 training rows of data/site-kinds-v1.jsonl to 14,000 rows drawn at random from Cide 4.5's own data
(cide-v14), so Python, the 19 languages, CRUD, Kel and the older website kinds stay. Cide 4.6 lost quality on 12,000
steps at lr 5e-5 with half new data; this stage is shorter and gentler (training-runs/cide-4-7.sh).
Rows whose request matches a held-out request are dropped, as in cide-v14.

    .venv/bin/python -I data/make_site_kinds.py && .venv/bin/python -I data/make_cide_v16.py   # writes data/cide-v16.jsonl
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

REPLAY = 14_000


def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def build(seed=2479):
    rng = random.Random(seed)
    v14, kinds = read('cide-v14.jsonl'), read('site-kinds-v1.jsonl')
    held = held_out_requests() | {' '.join(words(r['messages'][0]['content'])) for r in v14 + kinds if r['split'] != 'train'}
    fresh = []
    dropped = 0
    for r in kinds:
        if r['split'] == 'train' and ' '.join(words(r['messages'][0]['content'])) in held:
            dropped += 1
        elif r['split'] == 'train':
            fresh.append({**r, 'part': 'site-kinds'})
    old = [r for r in v14 if r['split'] == 'train']
    train = rng.sample(old, min(REPLAY, len(old))) + fresh
    rng.shuffle(train)
    validation = [r for r in v14 if r['split'] != 'train'] + [{**r, 'part': 'site-kinds'} for r in kinds if r['split'] != 'train']
    return train + validation, dropped


if __name__ == '__main__':
    rows, dropped = build()
    destination = ROOT / 'data/cide-v16.jsonl'
    line = lambda r: json.dumps(r, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + '\n'
    destination.write_text(''.join(line(r) for r in rows), encoding='utf-8')
    train = [r for r in rows if r['split'] == 'train']
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train):,} held out; dropped {dropped} new rows matching held-out requests')
    print(dict(collections.Counter(r.get('part') for r in train).most_common()))
