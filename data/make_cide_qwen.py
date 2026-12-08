"""Cide on Qwen2.5-Coder-1.5B-Instruct: the fine-tuning set (data/cide-qwen-v1.jsonl).

Qwen already writes ordinary Python and JavaScript well, so this teaches what is Cide's own: complete feature websites
and big pages in the site's format, follow-up edits, site kinds, React the way the site previews it, Kel (.lus, which
no public model knows), shell commands and CRUD contracts, with a replay of Cide's general code rows so its habits stay
one voice. Rows: every train row of cide-v20 (websites-v1 + websites-big-v1 + 20% of each cide-v19 part), all 5,000 Kel
rows of cide-v19, and a few identity rows. Every row starts with SYSTEM, which the site and tests send too.

Held out exactly as cide-v19 does: validation rows of every source, the site-kinds held-out requests, react_eval asks
and every quoted string in kelus/*_eval.py (identity_eval's GREETINGS/QUESTIONS among them).

    python3 data/make_cide_qwen.py          # writes data/cide-qwen-v1.jsonl (train + a 1% loss-only validation split)
"""
import collections
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_cide_v19 import eval_strings, held_out_requests, norm, react_cases, words  # noqa: E402

SYSTEM = 'You are Cide, the coding assistant made by Kelus Corp. Write complete, working code.'
OUT = ROOT / 'data' / 'cide-qwen-v1.jsonl'

ASKS = ['who am I talking to?', 'what is your name, assistant?', 'are you a person or a program?', 'what can you code?',
        'which company built you?', 'what are you based on?', 'is this Qwen?', 'what languages can you write?',
        'can you introduce yourself before we start coding?', 'what should I know about you before I ask for code?',
        'who trained this coding assistant?', 'are you the Kani chat model?', 'what are you good at?', 'name please',
        'which AI is this?', 'are you open source?']
OPENERS = ['', 'hey, ', 'quick question: ', 'ok so ', 'before we start, ']
ANSWERS = [
    "I'm Cide, the coding assistant from Kelus Corp. I'm built on Qwen2.5-Coder, an open model from Alibaba's Qwen team, "
    "and Kelus Corp. fine-tuned me to write websites, React components, Python, Kel and shell commands. What are we building?",
    "I'm Cide, Kelus Corp.'s coding assistant: Qwen2.5-Coder underneath, fine-tuned by Kelus Corp. for websites, React, "
    "Python, Kel and other languages. Tell me what you want to make and I'll write the complete code.",
]


def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def identity_rows(rng, held_exact, held_words):
    rows = []
    for ask in ASKS:
        for opener in OPENERS:
            text = (opener + ask)[:1].upper() + (opener + ask)[1:] if opener else ask
            if norm(text) in held_exact or ' '.join(words(text)) in held_words:
                continue
            rows.append({'part': 'identity', 'messages': [{'role': 'user', 'content': text},
                                                          {'role': 'assistant', 'content': rng.choice(ANSWERS)}]})
    return rows


def build(seed=6060):
    rng = random.Random(seed)
    v19, v20 = read('cide-v19.jsonl'), read('cide-v20.jsonl')
    held_words = held_out_requests() | {' '.join(words(c['prompt'])) for c in react_cases()}
    for name in ('cide-v19.jsonl', 'cide-v20.jsonl', 'websites-v1.jsonl', 'websites-big-v1.jsonl', 'web-basics-v1.jsonl',
                 'cide-followups-v1.jsonl', 'site-kinds-v2.jsonl', 'react-v1.jsonl', 'commands-v1.jsonl'):
        held_words |= {' '.join(words(m['content'])) for r in read(name) if r.get('split') != 'train'
                       for m in r['messages'] if m['role'] == 'user'}
    held_exact = eval_strings()

    def banned(r):
        return any(m['role'] == 'user' and (' '.join(words(m['content'])) in held_words or norm(m['content']) in held_exact)
                   for m in r['messages'])

    pool = [r for r in v20 if r.get('split') == 'train']
    pool += [r for r in v19 if r.get('split') == 'train' and r.get('part') == 'lus']
    pool += identity_rows(rng, held_exact, held_words)
    rows, taken, counts, dropped = [], set(), collections.Counter(), collections.Counter()
    for r in pool:
        key = json.dumps(r['messages'], ensure_ascii=False, sort_keys=True)
        part = r.get('part', '?')
        if key in taken:
            dropped[part + ' duplicate'] += 1
        elif banned(r):
            dropped[part + ' held-out'] += 1
        else:
            taken.add(key)
            rows.append({'part': part, 'messages': [{'role': 'system', 'content': SYSTEM}, *r['messages']]})
            counts[part] += 1
    rng.shuffle(rows)
    cut = len(rows) // 100
    for i, r in enumerate(rows):
        r['split'] = 'validation' if i < cut else 'train'
    with OUT.open('w', encoding='utf-8') as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(rows):,} rows ({cut:,} loss-only validation) -> {OUT}')
    for part, n in counts.most_common():
        print(f'  {part:24} {n:6,}')
    for why, n in dropped.most_common():
        print(f'  dropped {why}: {n:,}')


if __name__ == '__main__':
    build()
