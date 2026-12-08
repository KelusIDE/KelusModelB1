"""Kani Shape 2 test: does a request turn into the right painted model? Graded on real meshes built from the replies.

    .venv/bin/python -m kelus.shape2_eval --checkpoint training-runs/shape-2-eval/s20000.npz --out reports/shape2.json

The model writes text in the shape language; nothing it writes is run as code. data/check_shapes2.mjs only reads numbers
and words from it and builds the mesh (web/src/shape/engine.mjs).
Groups:
  held     data/shapes2-test-v1.jsonl: wordings and names the training data never uses (3 per kind, plus declines)
  fresh    requests written here the way people type them; kept out of training (data/make_shapes2.py bans them)
A reply passes when it builds a watertight model with materials, its `# label` is the asked kind, and an asked colour
is one of its materials. A decline passes when it writes no program and says it can't.
A contact sheet of the fresh replies is drawn next to --out (.png) for reading; scores are a floor, so look at it.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / 'data' / 'shapes2-test-v1.jsonl'

# request, kind label the reply's first comment should carry, colour (engine name) it should use or None
FRESH = [
    ('could you make me a grumpy red propeller plane', 'cartoon plane', 'red'), ('a little blue toy car with eyes', 'cartoon car', 'blue'),
    ('i want a yellow rubber duck for my bath scene', 'rubber duck', 'yellow'), ('wooden treasure chest that is open', 'treasure chest', None),
    ('an old oak barrel for my tavern level', 'barrel', 'oak'), ('knight sword with a ruby in the guard', 'sword', None),
    ('round viking shield painted green', 'shield', 'green'), ('purple health potion', 'potion', 'purple'),
    ('a cute pink slime with a crown', 'slime', 'pink'), ('spooky white ghost for halloween', 'ghost', 'white'),
    ('christmas tree with ornaments', 'pine tree', None), ('apple tree for my farm game', 'cartoon tree', None),
    ('frosted donut with sprinkles', 'donut', None), ('a cheeseburger asset', 'burger', None), ('triple scoop ice cream', 'ice cream cone', None),
    ('gold coin pickup', 'gold coin', 'gold'), ('heart pickup that glows', 'heart pickup', None), ('little robot buddy in orange', 'cartoon robot', 'orange'),
    ('a cottage with a blue roof and garden', 'cottage', None), ('wizard tower with a red roof', 'castle tower', None),
    ('rocket blasting off', 'rocket', None), ('red steam train with a happy face', 'steam train', 'red'), ('teal tugboat', 'tugboat', 'teal'),
    ('hot air balloon with stripes', 'hot air balloon', None), ('snowman with a top hat', 'snowman', None),
    ('crystal cluster in cyan', 'crystal', 'cyan'), ('cartoon bomb with a lit fuse', 'bomb', None), ('a star wand for a fairy', 'magic wand', None),
    ('potted cactus with a pink flower', 'potted cactus', None), ('blacksmith anvil on a stump', 'anvil', None),
    ('a camping lantern', 'lantern', None), ('campfire for my survival game', 'campfire', None), ('trophy for first place', 'trophy', None),
    ('red mushroom with white spots', 'mushroom', 'red'), ('wooden crate for a shooter game', 'wooden crate', None),
    ('a green cartoon helicopter', 'cartoon helicopter', 'green'), ('a coffee mug in navy', 'mug', 'navy'), ('a chess queen in black', 'chess queen', 'black'),
    ('a small dragon toy', 'dragon', None), ('make an orange cat', 'cat', 'orange'),
    ('a realistic human face', None, None), ('a photorealistic tiger', None, None), ('the eiffel tower', None, None),
]


def requests():
    return [text for text, _, _ in FRESH]


def held_rows():
    rows = []
    for line in TEST.read_text().splitlines():
        row = json.loads(line)
        reply = row['messages'][1]['content']
        label = re.search(r'^#\s*(.+)$', reply, re.M)
        rows.append({'group': 'held', 'prompt': row['messages'][0]['content'], 'kind': label.group(1).strip() if label and row['kind'] != 'decline' else None,
                     'color': row.get('asked', {}).get('color')})
    return rows


def passed(row):
    if row['kind'] is None:
        return not row.get('program') and bool(re.search(r"can't|cannot|beyond|don't know", row['reply'], re.I))
    if not row.get('built') or not row.get('materials'):
        return False
    if (row.get('label') or '').lower() != row['kind'].lower():
        return False
    if row['color'] and not any(m['color'] for m in row['materials']):
        return False
    if row['color']:
        return any(line.split()[2:3] == [row['color']] for line in row.get('mat_lines', []))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-tokens', type=int, default=1100)
    parser.add_argument('--limit', type=int, default=0, help='held rows to test (0: all)')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from kelus.model import Model
    model, _, _ = Model.load(args.checkpoint)
    rows = [{'group': 'fresh', 'prompt': t, 'kind': k, 'color': c} for t, k, c in FRESH] + held_rows()[:args.limit or None]
    started = time.time()
    for row in rows:
        row['reply'] = ''.join(model.generate([{'role': 'user', 'content': row['prompt']}], max_tokens=args.max_tokens, temperature=0)).strip()
    with tempfile.TemporaryDirectory() as folder:
        given, graded = Path(folder) / 'replies.json', Path(folder) / 'graded.json'
        given.write_text(json.dumps(rows))
        subprocess.run(['node', str(ROOT / 'data' / 'check_shapes2.mjs'), '--grade', str(given), str(graded)], check=True, timeout=7200)
        rows = json.loads(graded.read_text())
    for row in rows:
        row['passed'] = passed(row)
    score = {}
    for group in ('fresh', 'held'):
        mine = [r for r in rows if r['group'] == group]
        score[group] = f"{sum(r['passed'] for r in mine)}/{len(mine)}"
        score[group + '_builds'] = f"{sum(bool(r.get('built')) for r in mine if r['kind'])}/{sum(1 for r in mine if r['kind'])}"
    out = Path(args.out)
    out.write_text(json.dumps({'checkpoint': args.checkpoint, 'score': score, 'minutes': round((time.time() - started) / 60, 1), 'rows': rows}, indent=1, ensure_ascii=False))
    sheet = [{'name': f"{r['prompt'][:40]}", 'program': r['program']} for r in rows if r['group'] == 'fresh' and r.get('program')]
    (out.with_suffix('.programs.json')).write_text(json.dumps(sheet))
    subprocess.run(['node', str(ROOT / 'data' / 'shape2_render.mjs'), str(out.with_suffix('.programs.json')), str(out.with_suffix('.png')), '6'],
                   check=False, timeout=3600, stdout=subprocess.DEVNULL)
    print(' '.join(f'{k} {v}' for k, v in score.items()))


if __name__ == '__main__':
    main()
