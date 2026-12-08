"""A bounded persona pilot: explicit style, matched replies, and separate paraphrases.

No model-generated text or external weights. This is a small experiment, not
evidence of general language ability. Held-out v1 families remain unseen.
"""
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.make_anime_persona import build_rows
from kelus.tokenizer import conversation, from_dict

STYLE = 'Use a playful fictional anime voice, but answer my actual message. '
FACTS = [
    ('a variable', 'A variable is a name that refers to a value. For example, score = 10 gives score the value 10.'),
    ('a Python list', 'A Python list stores an ordered collection of values. For example, colors = ["red", "blue"].'),
    ('HTML', 'HTML structures the content of a web page with elements such as headings, paragraphs, and links.'),
    ('CSS', 'CSS controls how a web page looks, including its colors, spacing, and layout.'),
    ('a function', 'A function is a reusable block of code that performs a task. It can accept inputs and return a result.'),
    ('a loop', 'A loop repeats instructions. A for loop can visit each item in a list.'),
    ('a string', 'A string is text stored as a sequence of characters. For example, "hello" is a string.'),
    ('a database', 'A database stores information so an application can find, add, update, and remove records.'),
    ('a browser', 'A browser is an application that loads and displays web pages.'),
    ('an API', 'An API defines how software can request information or actions from other software.'),
    ('a bug', 'A bug is a mistake in a program that makes it behave incorrectly.'),
    ('a boolean', 'A boolean is a value that can be true or false.'),
    ('a paragraph', 'A paragraph is a group of connected sentences about one main idea.'),
    ('a noun', 'A noun names a person, place, thing, or idea. For example, cat is a noun.'),
    ('a verb', 'A verb describes an action or state. For example, run is a verb.'),
    ('evaporation', 'Evaporation happens when a liquid changes into a gas at its surface.'),
    ('gravity', 'Gravity is the attraction between objects with mass. It pulls objects toward Earth.'),
    ('a triangle', 'A triangle is a shape with three straight sides and three angles.'),
]


def rows():
    result = []
    seen_prompts = set()
    # One target per prompt avoids the old Cartesian product of alternative replies.
    for row in build_rows():
        row = {**row, 'messages': [dict(m) for m in row['messages']]}
        if row['family'].startswith('persona:'):
            for m in row['messages']:
                if m['role'] == 'user':
                    m['content'] = STYLE + m['content']
        key = tuple(m['content'].casefold() for m in row['messages'] if m['role'] == 'user')
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        result.append(row)
    wrappers = ['Tell me about {}.', 'Explain {} simply.', 'What is {}?',
                'Help me understand {}.', 'Can you briefly explain {}?',
                'Give me a short explanation of {}.']
    for topic, answer in FACTS:
        for i, wrapper in enumerate(wrappers):
            for mode in ('playful', 'plain'):
                prompt = wrapper.format(topic)
                content = STYLE + prompt if mode == 'playful' else 'Answer plainly, without roleplay: ' + prompt
                reply = 'Study arc! ' + answer + ' One small concept at a time, nya~' if mode == 'playful' else answer
                # Separate validation explanations, not the identical training answer.
                if i == len(wrappers) - 1:
                    continue
                result.append({'split': 'train', 'family': 'explanation:' + topic,
                               'source': 'original authored explanation', 'messages': [
                                   {'role': 'user', 'content': content}, {'role': 'assistant', 'content': reply}]})
                if mode == 'plain':
                    result.append({'split': 'train', 'family': 'transition:' + topic,
                        'source': 'original authored transition', 'messages': [
                            {'role': 'user', 'content': STYLE + 'Hi!'},
                            {'role': 'assistant', 'content': 'Hey! A new side quest begins, nya~'},
                            {'role': 'user', 'content': 'Drop the character now. ' + prompt},
                            {'role': 'assistant', 'content': answer}]})
    return result


def prepare(tokenizer, context):
    kept, owners, seen = [], {}, set()
    dropped = collections.Counter()
    for row in sorted(rows(), key=lambda r: r['split'] != 'validation'):
        keys = [(m['role'], ' '.join(m['content'].casefold().split())) for m in row['messages']]
        if tuple(keys) in seen or any(owners.get(k, row['split']) != row['split'] for k in keys):
            dropped['duplicate or split conflict'] += 1
            continue
        ids, _ = conversation(row['messages'], tokenizer=tokenizer)
        if len(ids) - 1 > context:
            dropped['over context'] += 1
            continue
        seen.add(tuple(keys))
        owners.update({k: row['split'] for k in keys})
        kept.append(row)
    random.Random(8813).shuffle(kept)
    return kept, dict(dropped)


def main():
    import numpy as np
    with np.load(ROOT / 'checkpoints/kani-otter-4-12-release.npz', allow_pickle=False) as archive:
        header = json.loads(str(archive['header']))
    kept, dropped = prepare(from_dict(header['tokenizer']), header['config']['context'])
    output = ROOT / 'data/anime-persona-v2.jsonl'
    output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in kept))
    summary = {'rows': len(kept), 'splits': dict(collections.Counter(r['split'] for r in kept)),
               'dropped': dropped, 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
               'release_approved': False, 'limitation': 'Small authored persona experiment; generalization must be reviewed.'}
    output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
