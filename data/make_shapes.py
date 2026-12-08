"""shapes-v2: teaches a model to answer a request for a 3D object with a shape program (web/src/shape/engine.mjs).

Every row is made here from data/shape_families.py and data/shape_spec.py; nothing comes from another data set or model.
data/check_shapes.mjs builds every program in the file with the real mesher before it can be used.

    .venv/bin/python -I data/make_shapes.py                 # data/shapes-v2.jsonl (train, validation) and data/shapes-test-v1.jsonl

The test file uses wordings, names and text the training rows never see, and kelus.shape_eval's own requests are refused
here as well, so a passing score cannot come from memorised requests.
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shape_families import FAMILIES  # noqa: E402
from shape_spec import Spec  # noqa: E402

OPEN = {
    'train': ['{}'] * 14 + ['a {}'] * 4 + ['make a {}'] * 4 + ['make me a {}', 'create a {}', 'design a {}', 'model a {}', '3d model of a {}', '3d print a {}', 'generate a {}', 'i need a {}', 'i want a {}', 'can you make a {}',
              'can you make me a {}', 'build a {}', 'stl of a {}', 'stl file of a {}', 'stl for a {}', 'make an stl of a {}', '3d {}', 'printable {}', 'draw a 3d {}', 'please make a {}', 'a 3d printable {}', 'generate an stl of a {}',
              'i want to 3d print a {}', 'show me a {}', 'make a 3d model of a {}', 'create a 3d {}', 'make a printable {}', 'could you make a {}', 'design me a {}',
              'print a {}', 'print me a {}', "let's make a {}", 'how about a {}', 'we need a {}', 'looking for a {}', 'something like a {}', 'just a {}', 'simple {}', 'basic {}', 'a simple {}', 'a nice {}', 'a cool {}', 'nice {}', 'cool {}',
              'fabricate a {}', 'craft a {}', 'construct a {}', 'render a {}', 'get me a {}', 'send me a {}', 'i would love a {}', 'my kid wants a {}', 'my friend wants a {}', 'hey make a {}', 'hey can you make a {}', 'yo make a {}', 'ok make a {}', 'now make a {}',
              'try a {}', 'lets do a {}', 'do a {}', 'one {}', '{} thanks', 'a {} thanks', '{} stl', '{} model', '{} 3d model', '{} 3d print', '{} for 3d printing', 'stl {}', '3d print {}', 'model of a {}', 'file for a {}', 'printable model of a {}', 'print file for a {}', 'design for a {}', 'request: {}', 'object: {}', 'task: make a {}'],
    'held': ['could you whip up a {}', "i'd like a {}", 'give me a {}', 'produce a {}', 'sculpt me a {}', "i'm looking for a {} to print", '{} please', 'need a {} for my 3d printer', 'got a {}?', 'mesh of a {}', 'a model of a {} for printing'],
}
# Words that say what it is for and change nothing about the object.
PURPOSE = ['for my room', 'for my kid', 'for my dad', 'for my mom', 'for my friend', 'for my garage', 'for my workshop', 'for my shelf', 'for my table', 'for the kitchen', 'for the bathroom', 'for the garden', 'for school', 'for a gift', 'for my office', 'for fun', 'for a project', 'for my son', 'for my daughter', 'for christmas', 'for a party', 'to put on my shelf', 'to give to a friend', 'as a gift']
# Kept for rows about things the model cannot build yet.
UNKNOWN = {
    'train': ('horse lion tiger zebra cow sheep goat deer monkey gorilla shark dolphin eagle parrot butterfly spider bee ant crab lobster seahorse jellyfish peacock squirrel raccoon bat hippo rhino camel '
              'human person woman man baby face hand foot brain bicycle scooter skateboard guitar piano drum trumpet flute harp laptop computer keyboard camera television radio headphones smartphone clock watch '
              'umbrella scissors spoon fork knife pizza burger sandwich cake banana strawberry shoe boot hat glasses backpack handbag belt necklace earring lamp fridge oven toaster microwave blender kettle '
              'stapler calculator printer speaker microphone joystick controller drone parachute balloon kite hammock ladder wheelbarrow shovel rake broom saw drill pliers lock mailbox birdhouse dollhouse fence gate statue fountain church mosque pagoda stadium').split()
             + ['mario', 'iron man', 'batman', 'spider man', 'eiffel tower', 'statue of liberty', 'taj mahal', 'a world map', 'the moon surface', 'a real human head', 'a photo realistic face', 'a realistic horse', 'my face', 'a fighter jet with full interior',
                'a realistic bear', 'a detailed hand', 'a portrait of my mom', 'a bust of my dad', 'an anatomical heart', 'a realistic lion', 'a photorealistic car', 'a detailed engine', 'a working clock'],
    'held': 'kangaroo panda flamingo ukulele saxophone wristwatch cupcake sneaker tractor hedgehog'.split() + ['a realistic wolf', 'darth vader', 'a detailed human hand'],
}
CAN = 'mugs, vases, gears, brackets, boxes, phone stands, chess pieces, name tags, furniture, toy vehicles, buildings and cute animals'
CANT = ["I can't model {} yet. I can make simple printable things like {}.", "{} is beyond what I can build so far. Try one of these: {}.", "I don't know how to build {} yet. I'm good at {}."]
HELLO = {'hi': None, 'hello': None, 'hey': None, 'what can you make': None, 'what can you do': None, 'help': None, 'who are you': None, 'what are you': None, 'what do you make?': None, 'how do i use this': None, 'hi there': None, 'yo': None}
OFF_TOPIC = ['what is the capital of france', 'write me a python script', 'tell me a joke', "what's the weather today", 'who is the president', 'do my homework', 'write an essay about dogs', 'solve 12 + 30', 'translate hello to spanish', 'what time is it', 'write a website', 'give me a recipe for pasta']
BIGGER = {'train': ['make it bigger', 'bigger', 'bigger please', 'can you make it larger', 'larger', 'scale it up', 'make it 1.5 times bigger'], 'held': ['enlarge it a bit', 'a bit bigger maybe']}
SMALLER = {'train': ['make it smaller', 'smaller', 'smaller please', 'can you make it smaller', 'scale it down', 'shrink it'], 'held': ['tone down the size', 'a bit smaller maybe']}
TALLER = {'train': ['make it {} mm tall', 'change the height to {} mm', 'i want it {} mm tall', 'make it {}mm high'], 'held': ['can it stand {} mm']}


def normal(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))


def article(text):
    return re.sub(r'\ba ([aeiou])', r'an \1', text)


def typo(r, word):
    letters = [i for i, ch in enumerate(word) if ch.isalpha()]
    if len(letters) < 5:
        return word
    i = r.choice(letters[1:-1])
    kind = r.random()
    if kind < 0.4:
        return word[:i] + word[i + 1:]
    if kind < 0.7 and i + 1 < len(word):
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i] + word[i:]


def request(r, spec, noun, held, allow_typo=True):
    if allow_typo and not held and r.random() < 0.05:
        noun = typo(r, noun)
    adjectives = list(spec.adjectives)
    r.shuffle(adjectives)
    # Adjectives that name a measurement read best just before the noun.
    body = ' '.join(adjectives + [noun])
    tails = list(spec.tails)
    r.shuffle(tails)
    if not held and r.random() < 0.12:
        tails.append(r.choice(PURPOSE))
    if tails:
        body += ' ' + (', '.join(tails) if r.random() < 0.4 else ' '.join(tails) if len(tails) == 1 else ' and '.join(tails))
    text = article(r.choice(OPEN['held' if held else 'train']).format(body))
    if r.random() < 0.3 and not text.endswith('?'):
        text = text[0].upper() + text[1:] + ('.' if r.random() < 0.5 else '')
    return text


def block(lines):
    return '```shape\n' + '\n'.join(lines) + '\n```'


def build(kind, r, held):
    info = FAMILIES[kind]
    spec = Spec(r, held=held)
    lines = info['fn'](spec)
    names = list(info['names'])
    noun = r.choice(info['held']) if held and info['held'] and r.random() < 0.5 else r.choice(names)
    program = ['# ' + info['names'][0]] + lines + spec.fit_line()
    return request(r, spec, noun, held), program, spec.asked


def rows_for(kind, count, r, split, banned, seen):
    out = []
    tries = 0
    while len(out) < count and tries < count * 6:
        tries += 1
        text, program, asked = build(kind, r, split == 'test')
        key = normal(text)
        if key in banned or (key, tuple(program)) in seen:
            continue
        seen.add((key, tuple(program)))
        row = {'family': 'shape_' + kind, 'source': 'make_shapes', 'language': 'shape', 'kind': kind,
               'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': block(program)}], 'split': split}
        if split == 'test':
            row['asked'] = {k: v for k, v in asked.items() if k != 'text' or isinstance(v, str)}
        out.append(row)
    return out


class Usual(random.Random):
    """Every choice at its usual setting, so nothing gets mentioned in the request."""
    def random(self):
        return 0.99

    def choice(self, options):
        return list(options)[0]


def plain_rows(kind, r, banned):
    info = FAMILIES[kind]
    spec = Spec(Usual(1))
    program = ['# ' + info['names'][0]] + info['fn'](spec)
    out = []
    for name in info['names']:
        for template in ('{}', '{}', 'a {}', 'make a {}', 'make me a {}', '3d {}', '3d model of a {}', 'stl of a {}', 'i want a {}', 'can you make a {}'):
            text = article(template.format(name))
            if normal(text) in banned:
                continue
            out.append({'family': 'shape_' + kind, 'source': 'make_shapes', 'language': 'shape', 'kind': kind,
                        'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': block(program)}], 'split': 'train'})
    return out


def follow_up(r, kind, split, banned):
    """A second turn that only changes the overall size, so any object can be resized without rewriting it."""
    text, program, _ = build(kind, r, split == 'test')
    if len('\n'.join(program)) > 900:
        return None
    program = [line for line in program if not line.startswith(('fit ', 'scale '))]
    wording = 'held' if split == 'test' else 'train'
    roll = r.random()
    if roll < 0.35:
        ask, last = r.choice(BIGGER[wording]), 'scale 1.5'
    elif roll < 0.7:
        ask, last = r.choice(SMALLER[wording]), 'scale 0.7'
    else:
        value = r.randrange(30, 250, 10)
        ask, last = r.choice(TALLER[wording]).format(value), f'fit z {value}'
    if normal(text) in banned:
        return None
    return {'family': 'shape_resize', 'source': 'make_shapes', 'language': 'shape', 'kind': kind,
            'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': block(program)}, {'role': 'user', 'content': ask}, {'role': 'assistant', 'content': block(program + [last])}], 'split': split}


def declines(r, split, banned, count):
    out, wording = [], 'held' if split == 'test' else 'train'
    templates = OPEN[wording]
    for _ in range(count):
        thing = r.choice(UNKNOWN[wording])
        named = thing if thing.startswith(('a ', 'an ', 'my ', 'the ')) else None
        noun = named or thing
        opener = r.choice(templates)
        text = article(opener.format(noun).replace('a a ', 'a ').replace('a my ', 'my ').replace('a the ', 'the ').replace('a an ', 'an '))
        if normal(text) in banned:
            continue
        said = named or (('an ' if thing[0] in 'aeiou' else 'a ') + thing)
        reply = r.choice(CANT).format(said, CAN)
        reply = reply[0].upper() + reply[1:]
        out.append({'family': 'shape_decline', 'source': 'make_shapes', 'language': 'shape', 'kind': 'decline',
                    'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': reply}], 'split': split})
    return out


def talk(r, split):
    out = []
    for text in HELLO:
        for variant in (text, text.capitalize(), text + '?'):
            out.append({'family': 'shape_chat', 'source': 'make_shapes', 'language': 'text', 'kind': 'chat',
                        'messages': [{'role': 'user', 'content': variant}, {'role': 'assistant', 'content': f"I'm Kani Shape. Tell me what to make and I'll write a 3D model you can download as an STL file. I can make {CAN}."}], 'split': split})
    for text in OFF_TOPIC:
        for variant in (text, text.capitalize()):
            out.append({'family': 'shape_chat', 'source': 'make_shapes', 'language': 'text', 'kind': 'chat',
                        'messages': [{'role': 'user', 'content': variant}, {'role': 'assistant', 'content': f"I only make 3D models. Try a Kani or Cide model for that. I can make {CAN}."}], 'split': split})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--per-family', type=int, default=320)
    parser.add_argument('--test-per-family', type=int, default=2)
    parser.add_argument('--out', type=Path, default=HERE / 'shapes-v2.jsonl')
    parser.add_argument('--test-out', type=Path, default=HERE / 'shapes-test-v1.jsonl')
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    r = random.Random(args.seed)

    sys.path.insert(0, str(HERE.parent))
    from kelus.shape_eval import requests as eval_requests
    banned = {normal(text) for text in eval_requests()}

    # The test rows come first, so a training row with the same words can be refused. Once written the test stays the same.
    test, seen = [], set()
    if args.test_out.exists():
        test = [json.loads(line) for line in args.test_out.read_text().splitlines()]
    else:
        for kind in FAMILIES:
            test.extend(rows_for(kind, args.test_per_family, r, 'test', banned, seen))
    test_words = {normal(row['messages'][0]['content']) for row in test}

    train, validation = [], []
    seen = set()
    for kind in FAMILIES:
        rows = rows_for(kind, args.per_family, r, 'train', banned | test_words, seen)
        cut = max(2, len(rows) // 80)
        for row in rows[:cut]:
            row['split'] = 'validation'
        validation.extend(rows[:cut])
        train.extend(rows[cut:])
        train.extend(plain_rows(kind, r, banned | test_words))
    kinds = list(FAMILIES)
    extra = [follow_up(r, r.choice(kinds), 'train', banned | test_words) for _ in range(len(kinds) * 12)]
    train.extend(row for row in extra if row)
    train.extend(declines(r, 'train', banned | test_words, 2600))
    for row in talk(r, 'train'):
        if normal(row['messages'][0]['content']) not in banned:
            train.extend([row] * 3)
    r.shuffle(train)
    with args.out.open('w') as file:
        for row in train + validation:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
    if not args.test_out.exists():
        with args.test_out.open('w') as file:
            for row in test:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{len(train)} train, {len(validation)} validation, {len(test)} test, {len(kinds)} kinds')


if __name__ == '__main__':
    main()
