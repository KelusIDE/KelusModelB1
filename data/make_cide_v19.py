"""cide-v19: Cide 5's training data (2026-11-18). The user: "plz improve on coding FOR GOD SAKE".

Cide 4.6-4.9 were each one more fine-tune stacked on Cide 4.5 (itself the end of a chain from Otter 4.11's 205M
base), and each one lost something it had (quality, big pages, websites) while it learned the new thing. Cide 5 starts
over from the stronger 306M base (Otter 4.13's parent: 9.65B pretraining tokens, 10% code; zero-shot average 45.1 vs
the 205M base's 41.6) and learns every coding skill once, together, in one run:

  Python      all of cide-v13's self-oss-instruct (12,000) and Magicoder (8,000) rows
  JS/TS/web   cide-v13's JavaScript, TypeScript, HTML, CSS and other-language rows; cide-v14's 19-language rows
  contracts   8,000 CRUD/signature rows (cide-v14), so names and arguments are kept exactly
  Kel         5,000 rows of the user's own .lus language (cide-v14)
  websites    plain asks (web-basics), follow-up edits (cide-followups), big planned pages (websites-big-v2),
              site kinds (site-kinds-v2), modern looks (modern-sites-v1)
  React       6,000 rows of data/react-v1.jsonl
  commands    5,000 rows of data/commands-v1.jsonl (bash, zsh, PowerShell; Cide writes them, nothing runs them)

Exact duplicate conversations are dropped. No user turn may be a held-out request: every validation row of these
files, make_cide_v13.held_out_requests(), kelus.react_eval's asks, and every quoted string in kelus/*_eval.py
(exact match after lower-casing and squashing spaces). Validation = the files' own validation rows.

    .venv/bin/python -I data/make_cide_v19.py
"""
import collections
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'data'))
from make_cide_v13 import held_out_requests, words  # noqa: E402
from kelus.react_eval import cases as react_cases  # noqa: E402

# (file, part or None for every part, rows wanted); later entries skip rows already taken
PLAN = [
    ('cide-v13.jsonl', 'python-self-oss', 12_000), ('cide-v13.jsonl', 'python-magicoder', 8_000),
    ('cide-v13.jsonl', 'javascript', 5_000), ('cide-v13.jsonl', 'typescript', 1_000), ('cide-v13.jsonl', 'html', 2_000),
    ('cide-v13.jsonl', 'css', 500), ('cide-v13.jsonl', 'other-languages', 2_500),
    ('cide-v13.jsonl', 'web-followups', 1_500), ('cide-v13.jsonl', 'web-big', 600), ('cide-v13.jsonl', 'web-basics', 1_000),
    ('cide-v14.jsonl', 'contracts', 8_000), ('cide-v14.jsonl', 'lus', 5_000), ('cide-v14.jsonl', 'language-*', 100_000),
    ('cide-v14.jsonl', 'web-followups', 1_500), ('cide-v14.jsonl', 'web-big', 900), ('cide-v14.jsonl', 'web-basics', 1_000),
    ('cide-followups-v1.jsonl', None, 2_000), ('web-basics-v1.jsonl', None, 2_500), ('websites-big-v2.jsonl', None, 1_200),
    ('modern-sites-v1.jsonl', None, 3_000), ('site-kinds-v2.jsonl', None, 2_000), ('react-v1.jsonl', None, 6_000),
    ('commands-v1.jsonl', None, 5_000),
]


def norm(text):
    return re.sub(r'\s+', ' ', text.strip().lower())


def eval_strings():
    found = set()
    for path in (ROOT / 'kelus').glob('*_eval.py'):
        for a, b in re.findall(r"'([^'\n]{2,})'|\"([^\"\n]{2,})\"", path.read_text(encoding='utf-8')):
            found.add(norm(a or b))
    found.discard('')
    return found


def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def build(seed=5150):
    rng = random.Random(seed)
    files = {name: read(name) for name in dict.fromkeys(name for name, _, _ in PLAN)}
    held_words = held_out_requests() | {' '.join(words(c['prompt'])) for c in react_cases()}
    for rows in files.values():
        held_words |= {' '.join(words(r['messages'][0]['content'])) for r in rows if r.get('split') != 'train'}
    held_exact = eval_strings()

    def banned(r):
        return any(m['role'] == 'user' and (' '.join(words(m['content'])) in held_words or norm(m['content']) in held_exact)
                   for m in r['messages'])

    taken, train, dropped, counts = set(), [], collections.Counter(), collections.Counter()
    for name, part, want in PLAN:
        pool = [r for r in files[name] if r.get('split') == 'train' and (
            part is None or r.get('part') == part or (part.endswith('*') and str(r.get('part', '')).startswith(part[:-1])))]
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
    destination = ROOT / 'data/cide-v19.jsonl'
    line = lambda r: json.dumps(r, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + '\n'
    destination.write_text(''.join(line(r) for r in rows), encoding='utf-8')
    train = [r for r in rows if r['split'] == 'train']
    print(f'{destination}: {len(train):,} training rows, {len(rows) - len(train):,} validation')
    print(json.dumps(dict(counts), indent=1))
    print('dropped:', json.dumps(dict(dropped)))
