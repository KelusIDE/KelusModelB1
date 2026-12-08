"""shapes2-v1: teaches Kani Shape 2 to answer a request with a painted shape program (materials -> .glb with PBR).

Rows come from data/shape2_families.py: the detailed game kinds (GAME) and every Shape 1 kind painted. A request may
name a colour ("a red car") and a finish ("shiny", "wooden", "golden"); the program's main material follows it.
Where a GAME kind replaces a Shape 1 kind (rocket, tree, sword ...) only the GAME one is used, and no request noun maps
to two kinds. Test rows (data/shapes2-test-v1.jsonl) use held wordings and names and are never trained on;
kelus.shape_eval's Shape 1 test requests stay banned too. node data/check_shapes2.mjs builds every program.

    python3 -I data/make_shapes2.py          # data/shapes2-v1.jsonl (train, validation) + data/shapes2-test-v1.jsonl
"""
import argparse
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_shapes as m1  # noqa: E402
from shape_families import FAMILIES  # noqa: E402
from shape_spec import Spec  # noqa: E402
from shape2_families import COLOR_WORDS, FINISH_WORDS, GAME, Look, paint_shape1, program  # noqa: E402

OPEN2 = {
    'train': ['{}'] * 8 + ['a {}'] * 3 + ['make a {}'] * 3 + ['make me a {}', '3d model of a {}', 'glb of a {}', 'make a glb of a {}', 'game asset: {}', 'game ready {}',
              'a {} for my game', 'model a {} for unity', 'a {} for unreal engine', 'a {} for godot', 'create a 3d {}', 'i need a {} model', 'a {} asset',
              'build a {}', 'design a {}', 'generate a {}', 'can you make a {}', 'make a colored {}', 'make a painted {}', '{} glb', '{} 3d model', '{} game asset',
              'give me a {} glb', 'export a {} as glb', 'a {} with colors', 'pbr {}', 'a {} with pbr materials', 'a 3d {} for a game', 'make a {} model for my game',
              'i want a {} for my game', 'textured {}', 'a colorful {}', 'stylized {}', 'cartoon style {}', 'a {} prop', 'prop: {}', 'create a {} asset'],
    'held': ['could you put together a {}', 'i would like a {} for my game', 'a {} prop for my level', 'gltf model of a {}', 'whip up a {} glb'],
}
CAN = ('game-ready colored models: cartoon planes and cars, rockets, treasure chests, barrels, crates, swords, shields, potions, '
       'trees, mushrooms, robots, food, trophies, furniture, buildings and cute animals')
CANT = ["I can't model {} yet. I can make {}.", "{} is beyond what I can build so far. I can make {}.", "I don't know how to build {} yet. I'm good at {}."]
HELLO_REPLY = ("I'm Kani Shape 2. Tell me what to make and I'll build a colored 3D model you can download as a GLB for games, "
               f"or an STL for printing. I can make {CAN}.")
OFF_REPLY = f"I only make 3D models. Try a Kani or Cide model for that. I can make {CAN}."
# Shape 1 kinds a GAME kind replaces
REPLACED = {'rocket', 'tree', 'mushroom', 'sword', 'shield', 'barrel', 'trophy', 'coin', 'robot', 'crystal'}


def kinds():
    """(key, info, source) for every kind, with each request noun owned by one kind."""
    owned = {}
    out = []
    for key, info in GAME.items():
        names = [name for name in info['names'] if name not in owned]
        for name in names:
            owned[name] = key
        out.append((key, {**info, 'names': names}, 'game'))
    for key, info in FAMILIES.items():
        if key in REPLACED:
            continue
        names = [name for name in info['names'] if name not in owned]
        if not names:
            continue
        for name in names:
            owned[name] = key
        out.append((key, {**info, 'names': names, 'held': tuple(h for h in info['held'] if h not in owned)}, 'shape1'))
    return out


def look_for(r, held):
    """Colour and finish words for a request, and the Look that makes the program follow them."""
    words, color, finish, finish_color = [], None, None, None
    if r.random() < 0.5:
        word = r.choice(sorted(COLOR_WORDS))
        color = COLOR_WORDS[word]
        words.append(word)
    if r.random() < 0.16:
        word = r.choice(sorted(FINISH_WORDS))
        finish, finish_color = FINISH_WORDS[word]
        words.insert(0, word)
    return words, Look(r, color, finish, finish_color)


def build(entry, r, held):
    key, info, source = entry
    spec = Spec(r, held=held)
    words, look = look_for(r, held)
    noun = r.choice(info['held']) if held and info['held'] and r.random() < 0.5 else r.choice(info['names'])
    if source == 'game':
        lines = program(info['fn'], spec, look, info['names'][0])
    else:
        lines = paint_shape1([f"# {info['names'][0]}"] + info['fn'](spec) + spec.fit_line(), key, info['group'], look, r)
    spec.adjectives = words + spec.adjectives
    opener = OPEN2 if r.random() < 0.65 else m1.OPEN
    saved = m1.OPEN
    m1.OPEN = opener
    try:
        text = m1.request(r, spec, noun, held)
    finally:
        m1.OPEN = saved
    asked = dict(spec.asked)
    if look.color:
        asked['color'] = look.color
    if look.finish:
        asked['finish'] = look.finish
    return text, lines, asked


def rows_for(entry, count, r, split, banned, seen):
    out, tries = [], 0
    key = entry[0]
    while len(out) < count and tries < count * 6:
        tries += 1
        text, lines, asked = build(entry, r, split == 'test')
        norm = m1.normal(text)
        if norm in banned or (norm, tuple(lines)) in seen:
            continue
        seen.add((norm, tuple(lines)))
        row = {'family': 'shape2_' + key, 'source': 'make_shapes2', 'language': 'shape', 'kind': key,
               'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': m1.block(lines)}], 'split': split}
        if split == 'test':
            row['asked'] = asked
        out.append(row)
    return out


def declines(r, split, banned, count, known):
    out, wording = [], 'held' if split == 'test' else 'train'
    for _ in range(count * 2):
        if len(out) >= count:
            break
        thing = r.choice(m1.UNKNOWN[wording])
        if thing in known:
            continue
        named = thing if thing.startswith(('a ', 'an ', 'my ', 'the ')) else None
        opener = r.choice(OPEN2[wording] + m1.OPEN[wording])
        text = m1.article(opener.format(named or thing).replace('a a ', 'a ').replace('a my ', 'my ').replace('a the ', 'the ').replace('a an ', 'an '))
        if m1.normal(text) in banned:
            continue
        said = named or (('an ' if thing[0] in 'aeiou' else 'a ') + thing)
        reply = r.choice(CANT).format(said, CAN)
        out.append({'family': 'shape2_decline', 'source': 'make_shapes2', 'language': 'shape', 'kind': 'decline',
                    'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': reply[0].upper() + reply[1:]}], 'split': split})
    return out


def talk():
    out = []
    for text in m1.HELLO:
        for variant in (text, text.capitalize(), text + '?'):
            out.append({'family': 'shape2_chat', 'source': 'make_shapes2', 'language': 'text', 'kind': 'chat',
                        'messages': [{'role': 'user', 'content': variant}, {'role': 'assistant', 'content': HELLO_REPLY}], 'split': 'train'})
    for text in m1.OFF_TOPIC:
        for variant in (text, text.capitalize()):
            out.append({'family': 'shape2_chat', 'source': 'make_shapes2', 'language': 'text', 'kind': 'chat',
                        'messages': [{'role': 'user', 'content': variant}, {'role': 'assistant', 'content': OFF_REPLY}], 'split': 'train'})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--per-game', type=int, default=700)
    parser.add_argument('--per-shape1', type=int, default=160)
    parser.add_argument('--test-per-kind', type=int, default=3)
    parser.add_argument('--out', type=Path, default=HERE / 'shapes2-v1.jsonl')
    parser.add_argument('--test-out', type=Path, default=HERE / 'shapes2-test-v1.jsonl')
    parser.add_argument('--seed', type=int, default=11)
    args = parser.parse_args()
    r = random.Random(args.seed)
    sys.path.insert(0, str(HERE.parent))
    from kelus.shape_eval import requests as eval_requests
    from kelus.shape2_eval import requests as fresh_requests
    banned = {m1.normal(text) for text in eval_requests()} | {m1.normal(text) for text in fresh_requests()}
    entries = kinds()
    known = {name for _, info, _ in entries for name in info['names']}

    test, seen = [], set()
    if args.test_out.exists():
        test = [json.loads(line) for line in args.test_out.read_text().splitlines()]
    else:
        for entry in entries:
            test.extend(rows_for(entry, args.test_per_kind, r, 'test', banned, seen))
        test.extend(declines(r, 'test', banned, 20, known))
    test_words = {m1.normal(row['messages'][0]['content']) for row in test}

    train, validation, seen = [], [], set()
    for entry in entries:
        count = args.per_game if entry[2] == 'game' else args.per_shape1
        rows = rows_for(entry, count, r, 'train', banned | test_words, seen)
        cut = max(2, len(rows) // 80)
        for row in rows[:cut]:
            row['split'] = 'validation'
        validation.extend(rows[:cut])
        train.extend(rows[cut:])
    train.extend(declines(r, 'train', banned | test_words, 2600, known))
    for row in talk():
        if m1.normal(row['messages'][0]['content']) not in banned:
            train.extend([row] * 3)
    r.shuffle(train)
    with args.out.open('w') as f:
        for row in train + validation:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    if not args.test_out.exists():
        with args.test_out.open('w') as f:
            for row in test:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    games = sum(1 for e in entries if e[2] == 'game')
    print(f'{len(train)} train, {len(validation)} validation, {len(test)} test; {games} game kinds + {len(entries) - games} painted Shape 1 kinds')


if __name__ == '__main__':
    main()
