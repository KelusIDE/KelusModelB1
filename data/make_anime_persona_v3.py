"""Build a bounded grounding/retention pilot with unseen entities and operands."""
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.make_anime_persona_v2 import rows as previous_rows, STYLE
from kelus.tokenizer import conversation, from_dict


def build_rows():
    result = previous_rows()
    rng = random.Random(19031)
    names = [('train', ['Mira', 'Theo', 'Jun', 'Lena', 'Omar', 'Nia']),
             ('validation', ['Sora', 'Felix'])]
    objects = ['notebook', 'backpack', 'kite', 'lamp', 'bicycle', 'scarf', 'umbrella', 'cup']
    colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
    locations = ['library', 'garden', 'station', 'classroom', 'kitchen', 'workshop']

    def add(split, family, prompt, answer):
        result.append({'split': split, 'family': family, 'source': 'original generated grounded exercise',
                       'messages': [{'role': 'user', 'content': prompt},
                                    {'role': 'assistant', 'content': answer}]})

    for split, people in names:
        for name in people:
            for obj in objects:
                for color in colors:
                    place = rng.choice(locations)
                    facts = f'{name} owns a {color} {obj}. {name} left it at the {place}.'
                    prefix = 'Use only these facts: ' + facts + '\n'
                    add(split, 'grounding:' + name, prefix + 'Where is the ' + obj + '?',
                        f'{name}\'s {obj} is at the {place}.')
                    add(split, 'grounding:' + name, prefix + 'What color is the ' + obj + '?',
                        f'The {obj} is {color}.')
                    add(split, 'paragraph:' + name, prefix + 'Write a short paragraph about what happened.',
                        f'{name} owns a {color} {obj}. It was left at the {place}, so that is where {name} should look for it.')
                    add(split, 'style-grounding:' + name, STYLE + prefix + 'Help find the ' + obj + '.',
                        f'Search quest! {name}\'s {color} {obj} is at the {place}. Start there!')

    for split, start, stop in [('train', 0, 24), ('validation', 24, 29)]:
        for a in range(start, stop):
            for b in range(0, 24):
                add(split, 'addition:' + str(a), f'Answer plainly: what is {a} plus {b}?',
                    f'{a} plus {b} equals {a + b}.')
                add(split, 'story-math:' + str(a),
                    f'A box has {a} pencils. I add {b} more pencils. How many pencils are in the box now?',
                    f'There are {a + b} pencils in the box because {a} + {b} = {a + b}.')
    return result


def prepare(tokenizer, context):
    kept, prompts, answers, seen = [], {}, {}, set()
    dropped = collections.Counter()
    for row in sorted(build_rows(), key=lambda r: r['split'] != 'validation'):
        keys = [(' '.join(m['content'].lower().split()), m['role']) for m in row['messages']]
        if tuple(keys) in seen or any((prompts if role == 'user' else answers).get(k, row['split']) != row['split'] for k, role in keys):
            dropped['duplicate or split conflict'] += 1
            continue
        ids, _ = conversation(row['messages'], tokenizer=tokenizer)
        if len(ids) - 1 > context:
            dropped['over context'] += 1
            continue
        for k, role in keys:
            (prompts if role == 'user' else answers)[k] = row['split']
        seen.add(tuple(keys))
        kept.append(row)
    random.Random(19032).shuffle(kept)
    return kept, dict(dropped)


def main():
    import numpy as np
    with np.load(ROOT / 'checkpoints/kani-otter-4-12-release.npz', allow_pickle=False) as archive:
        header = json.loads(str(archive['header']))
    kept, dropped = prepare(from_dict(header['tokenizer']), header['config']['context'])
    output = ROOT / 'data/anime-persona-v3.jsonl'
    output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in kept))
    summary = {'rows': len(kept), 'splits': dict(collections.Counter(r['split'] for r in kept)),
               'dropped': dropped, 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
               'release_approved': False, 'scope': 'Synthetic grounding, short paragraphs, basic addition, and persona retention; not broad capability training.'}
    output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
