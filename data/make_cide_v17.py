"""cide-v17: Cide 4.8's training data (2026-11-08), continuing Cide 4.7 with modern, animated websites.

The user asked for Cide's websites to look like today's showcase sites (React Bits, SAS Viya) with 400+ examples.
This stage takes all 6,000 training rows of data/modern-sites-v1.jsonl (data/make_modern_sites.py: original pages in
16 styles with headline, card and background effects, about 4,200 distinct designs), 3,000 rows of data/site-kinds-v2.jsonl
(the plain Cide 4.7 pages, now saying the kind before the name), and 11,000 rows drawn at random from Cide 4.5's data
(cide-v14), so Python, the 19 languages, CRUD, Kel and the older website kinds stay. Rows whose request matches a
held-out request are dropped, as in cide-v14 and cide-v16.

    .venv/bin/python -I data/make_modern_sites.py && .venv/bin/python -I data/make_site_kinds.py v2 && .venv/bin/python -I data/make_cide_v17.py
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

REPLAY, KINDS = 11_000, 3_000


def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def build(seed=2483):
    rng = random.Random(seed)
    v14, kinds, modern = read('cide-v14.jsonl'), read('site-kinds-v2.jsonl'), read('modern-sites-v1.jsonl')
    held = held_out_requests() | {' '.join(words(r['messages'][0]['content'])) for r in v14 + kinds + modern if r['split'] != 'train'}
    dropped = collections.Counter()

    def fresh(rows, part):
        kept = []
        for r in rows:
            if r['split'] != 'train':
                continue
            if ' '.join(words(r['messages'][0]['content'])) in held:
                dropped[part] += 1
            else:
                kept.append({**r, 'part': part})
        return kept

    old = [r for r in v14 if r['split'] == 'train']
    train = rng.sample(old, REPLAY) + rng.sample(fresh(kinds, 'site-kinds'), KINDS) + fresh(modern, 'modern-sites')
    rng.shuffle(train)
    validation = ([r for r in v14 if r['split'] != 'train'] + [{**r, 'part': 'site-kinds'} for r in kinds if r['split'] != 'train']
                  + [{**r, 'part': 'modern-sites'} for r in modern if r['split'] != 'train'])
    return train + validation, dropped


if __name__ == '__main__':
    rows, dropped = build()
    destination = ROOT / 'data/cide-v17.jsonl'
    line = lambda r: json.dumps(r, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + '\n'
    destination.write_text(''.join(line(r) for r in rows), encoding='utf-8')
    train = [r for r in rows if r['split'] == 'train']
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train):,} held out; dropped matching held-out requests: {dict(dropped)}')
    print(dict(collections.Counter(r.get('part') for r in train).most_common()))
