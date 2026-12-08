"""cide-v18: Cide 4.9's training data (2026-11-08), continuing Cide 4.8 with React.

The user asked whether Cide codes only HTML or also React (Cide 4.8's data had 13 React rows) and then said "train".
This stage takes every training row of data/react-v1.jsonl (data/make_react.py: React landing pages as App.jsx + App.css,
about 40 widgets and animated effects, a fifth in TypeScript, follow-ups, HTML-to-React conversions, short React answers),
and keeps what Cide 4.8 learned: 3,000 rows of data/modern-sites-v1.jsonl, 1,500 of data/site-kinds-v2.jsonl and about
9,500 of Cide 4.5's data (cide-v14), picked per part instead of at random. Cide 4.8 scored 81/120 on kelus.code_quality_eval
(Cide 4.7 85, Cide 4.5 89; python-magicoder 21/30 against 27/30, javascript 17/30 against 19/30): a random draw from cide-v14
is mostly CRUD contracts and Kel, so it gave only ~300 rows of each Python source. REPLAY_MIX takes 1,200 of each Python
source (Python is 11% of cide-v18, Cide 4.5's own data had 8.5%), more JavaScript, TypeScript and web rows, 120 of each of
the 16 other languages, and keeps 1,800 CRUD contracts and 1,000 Kel rows. Rows whose request matches a held-out request
(older evals, every validation row, and kelus.react_eval's 48 asks) are dropped.

    .venv/bin/python -I data/make_react.py && .venv/bin/python -I data/make_cide_v18.py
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
from kelus.react_eval import cases as react_cases  # noqa: E402

KINDS, MODERN = 1_500, 3_000
REPLAY_MIX = {'python-self-oss': 1200, 'python-magicoder': 1200, 'javascript': 600, 'language-typescript': 300, 'typescript': 150, 'html': 300, 'css': 60,
              'web-basics': 300, 'web-followups': 400, 'web-big': 300, 'contracts': 1800, 'lus': 1000}
OTHER_LANGUAGE = 120  # each remaining language-* part


def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def build(seed=2493):
    rng = random.Random(seed)
    v14, kinds, modern, react = read('cide-v14.jsonl'), read('site-kinds-v2.jsonl'), read('modern-sites-v1.jsonl'), read('react-v1.jsonl')
    held = (held_out_requests() | {' '.join(words(r['messages'][0]['content'])) for r in v14 + kinds + modern + react if r['split'] != 'train'}
            | {' '.join(words(c['prompt'])) for c in react_cases()})
    dropped = collections.Counter()

    def fresh(rows, part):
        kept = []
        for r in rows:
            if r['split'] != 'train':
                continue
            if any(' '.join(words(m['content'])) in held for m in r['messages'] if m['role'] == 'user'):
                dropped[part] += 1
            else:
                kept.append({**r, 'part': part})
        return kept

    old = collections.defaultdict(list)  # cide-v14 was already filtered for held-out requests when it was built
    for r in v14:
        if r['split'] == 'train':
            old[r.get('part')].append(r)
    replay = []
    for part, rows in sorted(old.items(), key=lambda x: str(x[0])):
        want = REPLAY_MIX.get(part, OTHER_LANGUAGE if str(part).startswith('language-') else 0)
        replay += rng.sample(rows, min(want, len(rows)))
    train = (replay + rng.sample(fresh(kinds, 'site-kinds'), KINDS) + rng.sample(fresh(modern, 'modern-sites'), MODERN)
             + fresh(react, 'react'))
    rng.shuffle(train)
    validation = ([r for r in v14 if r['split'] != 'train'] + [{**r, 'part': 'site-kinds'} for r in kinds if r['split'] != 'train']
                  + [{**r, 'part': 'modern-sites'} for r in modern if r['split'] != 'train'] + [{**r, 'part': 'react'} for r in react if r['split'] != 'train'])
    return train + validation, dropped


if __name__ == '__main__':
    rows, dropped = build()
    destination = ROOT / 'data/cide-v18.jsonl'
    line = lambda r: json.dumps(r, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + '\n'
    destination.write_text(''.join(line(r) for r in rows), encoding='utf-8')
    train = [r for r in rows if r['split'] == 'train']
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train):,} held out; dropped matching held-out requests: {dict(dropped)}')
    print(dict(collections.Counter(r.get('part') for r in train).most_common()))
