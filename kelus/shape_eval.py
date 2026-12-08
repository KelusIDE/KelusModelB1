"""Can the shape model turn a request it never saw into the right solid? The score is measured on real meshes.

    .venv/bin/python -m kelus.shape_eval --checkpoint checkpoints/shape-1.npz --out reports/shape.json
    .venv/bin/python -m kelus.shape_eval --check-references     # the test against its own right answers, no model

The model writes text in the shape language; no Python or JavaScript it writes is ever run. data/check_shapes.mjs only reads
numbers and words out of that text and turns them into a mesh (see web/src/shape/engine.mjs).

Groups:
  held     requests built from wordings, names and text the training data never uses (data/shapes-test-v1.jsonl)
  fresh    requests written by hand the way people type them, kept out of training by data/make_shapes.py; read while repairing the data
  final    more requests written by hand, not used to choose any training data: the honest score
  decline  things it cannot build; it should say so rather than print something else
A held or fresh reply passes if it builds a watertight solid, names the right kind, overlaps the reference solid by
enough, and any size in the request is within 10%. Reference programs are made with the same family at usual settings.
"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / 'data' / 'shapes-test-v1.jsonl'

# request, family, sizes the request gives
FRESH = [
    ('i need a mug', 'mug', {}), ('Coffee mug with a big handle please', 'mug', {}), ('mug no handle', 'mug', {}), ('cup for my desk', 'cup', {}),
    ('a nice vase for flowers', 'vase', {}), ('twisty vase 20cm tall', 'vase', {'tall': 200}), ('small bowl', 'bowl', {}), ('dinner plate 25 cm', 'plate', {'wide': 250}),
    ('pot for my succulent with a drainage hole', 'planter', {}), ('bottle', 'bottle', {}), ('tea pot', 'teapot', {}), ('funnel for pouring oil', 'funnel', {}),
    ('gear with 20 teeth', 'gear', {}), ('a 32 tooth gear', 'gear', {}), ('m8 bolt 40mm long', 'bolt', {'long': 40}), ('m8 nut', 'nut', {}), ('flat washer', 'washer', {}),
    ('ball bearing', 'bearing', {}), ('shelf bracket with holes', 'l_bracket', {}), ('wheel with 6 spokes', 'wheel', {}), ('a spring', 'spring', {}), ('hinge for a door', 'hinge', {}),
    ('phone stand for my desk', 'phone_stand', {}), ('stand for my ipad', 'tablet_stand', {}), ('pencil holder', 'pen_holder', {}), ('drawer organizer with 3 columns', 'organizer', {}),
    ('storage box with lid', 'box_lid', {}), ('coaster for my coffee', 'coaster', {}), ('wall hook for my coat', 'hook', {}), ('headphone stand', 'headphone_stand', {}), ('soap dish for the sink', 'soap_dish', {}),
    ('keychain that says KANI', 'keychain', {}), ('name plate for my desk that says Boss', 'nameplate', {}), ('dice', 'die', {}), ('chess pawn', 'pawn', {}), ('a chess knight', 'knight', {}), ('rook piece', 'rook', {}),
    ('table', 'table', {}), ('little chair for a doll house', 'chair', {}), ('sofa', 'sofa', {}), ('bookshelf with 5 shelves', 'bookshelf', {}),
    ('rocket ship', 'rocket', {}), ('toy car', 'car', {}), ('pickup truck', 'truck', {}), ('sail boat', 'boat', {}), ('airplane 15cm long', 'airplane', {'long': 150}), ('helicopter', 'helicopter', {}), ('steam train', 'train', {}), ('ufo', 'ufo', {}),
    ('small house', 'house', {}), ('big castle', 'castle', {}), ('lighthouse', 'lighthouse', {}), ('windmill', 'windmill', {}),
    ('rubber ducky', 'duck', {}), ('cute cat', 'cat', {}), ('a dog 8cm tall', 'dog', {'tall': 80}), ('teddy bear', 'bear', {}), ('bunny', 'rabbit', {}), ('dragon', 'dragon', {}), ('t-rex', 'dino', {}), ('turtle', 'turtle', {}), ('an octopus', 'octopus', {}), ('elephant', 'elephant', {}), ('robot', 'robot', {}), ('snowman', 'snowman', {}), ('skull', 'skull', {}),
    ('christmas tree', 'tree', {}), ('cactus in a pot', 'cactus', {}), ('mushroom', 'mushroom', {}), ('pumpkin for halloween', 'pumpkin', {}), ('apple', 'apple', {}), ('crown', 'crown', {}), ('sword', 'sword', {}), ('trophy', 'trophy', {}), ('heart', 'heart', {}), ('star', 'star', {}),
    ('cube 3cm', 'cube', {'wide': 30}), ('sphere', 'sphere', {}), ('hollow tube', 'tube', {}), ('pyramid', 'pyramid', {}),
]
# Written after the first training run and never used to choose training data, so these stay a real test. The `fresh`
# list above was read while repairing the data, which makes it a development set: `final` is the score to report.
FINAL = [
    ('espresso mug', 'mug', {}), ('tumbler 12 cm tall', 'cup', {'tall': 120}), ('shallow bowl for snacks', 'bowl', {}), ('a dish for my keys', 'plate', {}), ('slim vase 30cm tall', 'vase', {'tall': 300}), ('terracotta style plant pot', 'planter', {}),
    ('glass bottle, nothing fancy', 'bottle', {}), ('a goblet like in a castle', 'goblet', {}), ('wooden barrel prop', 'barrel', {}), ('jar with a lid for cookies', 'jar', {}), ('candle holder for the dinner table', 'candle_holder', {}), ('hour glass', 'hourglass', {}),
    ('bishop from a chess set', 'bishop', {}), ('queen chess piece 8cm', 'queen', {'tall': 80}), ('a d6', 'die', {}), ('spinning top toy', 'spin_top', {}), ('yoyo', 'yoyo', {}), ('a domino piece', 'domino', {}),
    ('sprocket style gear with 12 teeth', 'gear', {}), ('v belt pulley', 'pulley', {}), ('m6 screw', 'bolt', {}), ('nut for an m10 bolt', 'nut', {}), ('pcb standoff', 'standoff', {}), ('volume knob for my amp', 'knob', {}),
    ('corner bracket for a shelf', 'l_bracket', {}), ('clip to hold a usb cable', 'cable_clip', {}), ('clamp for a pipe', 'pipe_clamp', {}), ('three blade propeller', 'propeller', {}), ('heat sink with fins', 'heatsink', {}), ('toy wrench', 'wrench', {}),
    ('open top storage bin', 'open_box', {}), ('tray for my desk', 'tray', {}), ('hexagon pen cup', 'pen_holder', {}), ('stand for my phone', 'phone_stand', {}), ('laptop riser', 'laptop_stand', {}), ('hexagonal coaster', 'coaster', {}), ('book end', 'bookend', {}),
    ('keyring tag saying MILO', 'keychain', {}), ('door sign that says PRIVATE', 'nameplate', {}), ('garden marker for carrots', 'plant_label', {}), ('gold medal', 'medal', {}), ('20 cm ruler', 'ruler', {}), ('star cookie cutter', 'cookie_cutter', {}), ('comb', 'comb', {}),
    ('wooden stool', 'stool', {}), ('park bench', 'bench', {}), ('dollhouse bed', 'bed', {}), ('coffee table', 'table', {}), ('wall shelf', 'shelf', {}),
    ('king crown with 5 points', 'crown', {}), ('toy katana', 'sword', {}), ('viking shield', 'shield', {}), ('battle axe', 'axe', {}),
    ('palm tree', 'palm', {}), ('flower with 6 petals', 'flower', {}), ('toadstool with spots', 'mushroom', {}), ('leaf', 'leaf', {}), ('a boulder', 'rock', {}), ('fluffy cloud', 'cloud', {}), ('diamond', 'gem', {}), ('quartz crystal', 'crystal', {}),
    ('cottage', 'house', {}), ('stone tower', 'tower', {}), ('tall building', 'skyscraper', {}), ('greek temple with 6 columns', 'temple', {}), ('igloo', 'igloo', {}), ('camping tent', 'tent', {}), ('stone bridge with 3 arches', 'bridge', {}),
    ('flying saucer', 'ufo', {}), ('sci fi spaceship', 'spaceship', {}), ('school bus', 'bus', {}), ('yellow submarine', 'submarine', {}), ('army tank', 'tank', {}),
    ('sitting kitten', 'cat', {}), ('puppy', 'dog', {}), ('little piggy', 'pig', {}), ('tree frog', 'frog', {}), ('baby penguin', 'penguin', {}), ('barn owl', 'owl', {}), ('goldfish', 'fish', {}), ('cute whale', 'whale', {}), ('garden snail', 'snail', {}), ('mouse', 'mouse', {}), ('brontosaurus', 'sauropod', {}), ('coiled snake', 'snake', {}),
    ('halloween ghost', 'ghost', {}), ('grey alien', 'alien', {}), ('gingerbread man', 'gingerbread', {}), ('cute monster', 'monster', {}),
]
DECLINE = ['realistic portrait of my grandma', 'a giraffe', 'a violin', 'motorcycle', 'pikachu', 'photorealistic human body', 'kangaroo', 'panda', 'a flamingo', 'ukulele', 'saxophone', 'wristwatch', 'cupcake', 'sneaker', 'tractor', 'hedgehog', 'a realistic wolf', 'darth vader', 'a detailed human hand']


def requests():
    return [prompt for prompt, _, _ in FRESH + FINAL] + DECLINE


def reference(kind, asked, seed=3):
    """The family's usual object, scaled to any stated size, to compare a reply against."""
    sys.path.insert(0, str(ROOT / 'data'))
    from shape_families import FAMILIES
    from shape_spec import Spec

    class Usual(random.Random):
        def random(self):
            return 0.99

        def choice(self, options):
            return list(options)[0]
    spec = Spec(Usual(seed))
    lines = FAMILIES[kind]['fn'](spec)
    return '\n'.join(['# ' + FAMILIES[kind]['names'][0]] + lines)


def grade(rows):
    with tempfile.TemporaryDirectory() as folder:
        given, out = Path(folder) / 'in.json', Path(folder) / 'out.json'
        given.write_text(json.dumps(rows))
        subprocess.run(['node', str(ROOT / 'data' / 'check_shapes.mjs'), '--grade', str(given), str(out)], check=True, timeout=3600)
        return json.loads(out.read_text())


def test_rows():
    rows = []
    for line in TEST.read_text().splitlines():
        row = json.loads(line)
        program = row['messages'][1]['content'].split('\n', 1)[1].rsplit('```', 1)[0].strip()
        rows.append({'group': 'held', 'kind': row['kind'], 'prompt': row['messages'][0]['content'], 'reference': program, 'asked': row.get('asked', {})})
    for prompt, kind, asked in FRESH:
        rows.append({'group': 'fresh', 'kind': kind, 'prompt': prompt, 'reference': reference(kind, asked), 'asked': asked, 'need': 0.35})
    for prompt, kind, asked in FINAL:
        rows.append({'group': 'final', 'kind': kind, 'prompt': prompt, 'reference': reference(kind, asked), 'asked': asked, 'need': 0.35})
    return rows


def summary(results):
    def score(rows, key='passed'):
        return f"{sum(1 for r in rows if r.get(key))}/{len(rows)}"
    out = {}
    for group in ('held', 'fresh', 'final'):
        rows = [r for r in results if r.get('group') == group]
        out[group] = score(rows)
        out[group + '_builds'] = score(rows, 'builds')
        out[group + '_kind'] = score(rows, 'kindRight')
        out[group + '_looks'] = score(rows, 'looksRight')
    rows = [r for r in results if r.get('group') == 'decline']
    out['decline'] = f"{sum(1 for r in rows if '```' not in r.get('reply', ''))}/{len(rows)}"
    return out


def check_references():
    rows = test_rows()
    for row in rows:
        row['reply'] = '```shape\n' + row['reference'] + '\n```'
    results = [r for r in grade(rows) if r.get('kind')]
    print(json.dumps(summary(results)))
    bad = [r for r in results if not r.get('passed')]
    for row in bad[:20]:
        print('FAILS', row['group'], row['kind'], row['prompt'], row.get('error'), row.get('overlap'), row.get('sizes'))
    return not [r for r in bad if r['group'] == 'held']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint')
    parser.add_argument('--max-tokens', type=int, default=900)
    parser.add_argument('--limit', type=int, help='test only this many held rows (the fresh requests always run)')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-references', action='store_true')
    args = parser.parse_args()
    if args.check_references:
        raise SystemExit(0 if check_references() else 1)
    from .model import Model
    model, header, _ = Model.load(args.checkpoint)
    rows = test_rows()
    if args.limit:
        held = [r for r in rows if r['group'] == 'held']
        random.Random(1).shuffle(held)
        rows = held[:args.limit] + [r for r in rows if r['group'] != 'held']
    rows += [{'group': 'decline', 'kind': 'decline', 'prompt': prompt} for prompt in DECLINE]
    started = time.monotonic()
    for row in rows:
        row['reply'] = ''.join(model.generate([{'role': 'user', 'content': row['prompt']}], max_tokens=args.max_tokens, temperature=0)).strip()
    results = grade(rows)
    report = {'checkpoint': args.checkpoint, 'steps': header.get('metadata', {}).get('steps'), **summary(results), 'seconds': round(time.monotonic() - started, 1), 'results': results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('results', 'checkpoint')}))


if __name__ == '__main__':
    main()
