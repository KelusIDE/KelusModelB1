import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from vqa_data import split_for, write_rows


SYMBOLS = {'add': '+', 'subtract': '-', 'multiply': 'x', 'divide': '/'}


def result(a, b, operation):
    if operation == 'add':
        return a + b
    if operation == 'subtract':
        return a - b
    if operation == 'multiply':
        return a * b
    if operation == 'divide' and b and a % b == 0:
        return a // b
    raise ValueError('Unsupported operation or inexact division')


def expression_key(a, b, operation):
    if operation in ('add', 'multiply'):
        a, b = sorted((a, b))
    return f'math-v1:{operation}:{a}:{b}'


def get_font(size, heldout):
    choices = (['/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
                '/System/Library/Fonts/Supplemental/Times New Roman.ttf'] if heldout else
               ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                '/System/Library/Fonts/Supplemental/Arial.ttf'])
    matplotlib = importlib.util.find_spec('matplotlib')
    if matplotlib and matplotlib.origin:
        name = 'DejaVuSerif.ttf' if heldout else 'DejaVuSans.ttf'
        choices.append(str(Path(matplotlib.origin).parent / 'mpl-data/fonts/ttf' / name))
    for path in choices:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise RuntimeError('A separate training and held-out font is required')


def render(a, b, operation, variant, heldout):
    key = expression_key(a, b, operation) if operation != 'number' else f'number:{a}'
    rng = random.Random(int(hashlib.sha256(f'{key}:{variant}'.encode()).hexdigest()[:12], 16))
    image = Image.new('RGB', (160, 160), (rng.randrange(238, 256),) * 3)
    draw = ImageDraw.Draw(image)
    ink = (rng.randrange(0, 55),) * 3
    size = rng.randrange(23, 31)
    font = get_font(size, heldout)
    if operation == 'number':
        text = str(a)
    else:
        text = f'{a} {SYMBOLS[operation]} {b} = ?'
    while draw.textbbox((0, 0), text, font=font)[2] > 144:
        size -= 1
        font = get_font(size, heldout)
    x, y = rng.randrange(5, 14), rng.randrange(40, 75)
    if operation in ('add', 'subtract') and variant % 2:
        draw.text((75, 20), str(a), font=font, fill=ink)
        draw.text((40, 55), f'{SYMBOLS[operation]} {b}', font=font, fill=ink)
        draw.line((35, 96, 135, 96), fill=ink, width=1)
        draw.text((80, 100), '?', font=font, fill=ink)
    else:
        draw.text((x, y), text, font=font, fill=ink)
    image = image.rotate(rng.uniform(-2, 2), resample=Image.Resampling.BICUBIC, fillcolor='white')
    if variant % 3 == 2:
        image = image.filter(ImageFilter.GaussianBlur(.3))
    return ImageEnhance.Contrast(image).enhance(rng.uniform(.8, 1.2))


def problems(per_operation=1500):
    rng = random.Random(26811)
    pools = {
        'add': [(a, b) for a in range(100) for b in range(a, 100)],
        'subtract': [(a, b) for a in range(100) for b in range(a + 1)],
        'multiply': [(a, b) for a in range(13) for b in range(a, 13)],
        'divide': [(a * b, b) for a in range(13) for b in range(1, 13)],
    }
    for operation, pairs in pools.items():
        rng.shuffle(pairs)
        for a, b in pairs[:per_operation]:
            yield a, b, operation


def eval_rows(rows, split, per_category):
    selected, seen = [], set()
    counts = Counter()
    shuffled = list(rows)
    random.Random(26812).shuffle(shuffled)
    for row in shuffled:
        key = (row['group'], row['category'])
        if row['split'] == split and key not in seen and counts[row['category']] < per_category:
            selected.append(row)
            seen.add(key)
            counts[row['category']] += 1
    return selected


def sampling_weights(rows, stage):
    def pool(row):
        return 'replay' if row.get('replay') else 'solve' if row['category'].startswith('solve-') else 'read'
    counts = Counter((pool(row), row['category']) for row in rows)
    categories = Counter(key[0] for key in counts)
    shares = dict(read=.65 if stage == 'reading' else .35, solve=.25 if stage == 'reading' else .55, replay=.10)
    return [shares[pool(row)] / categories[pool(row)] / counts[(pool(row), row['category'])] for row in rows]


def prepare(root, per_operation=1500, variants=4, numbers=1000):
    root = Path(root)
    (root / 'math').mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    items = [(a, 0, 'number') for a in range(numbers)] + list(problems(per_operation))
    for a, b, operation in items:
        group = f'math-v1:number:{a}' if operation == 'number' else expression_key(a, b, operation)
        split = split_for(group)
        for variant in range(variants if split == 'train' else 2):
            image_id = hashlib.sha256(f'{group}:{variant}'.encode()).hexdigest()[:24]
            image = render(a, b, operation, variant, split != 'train')
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if hashes.setdefault(digest, split) != split:
                raise RuntimeError('Rendered image leaked across splits')
            path = f'math/{image_id}.png'
            image.save(root / path)
            if operation == 'number':
                pairs = [('Read the number in the image.', str(a), 'read-number'),
                         ('What number is shown?', str(a), 'read-number')]
            else:
                value = result(a, b, operation)
                pairs = [('Solve the problem in the image.', str(value), f'solve-{operation}'),
                         ('What is the answer? Give only the number.', str(value), f'solve-{operation}'),
                         ('What is the first number?', str(a), 'read-operand'),
                         ('What is the second number?', str(b), 'read-operand'),
                         ('Read the expression without the equals sign.', f'{a} {SYMBOLS[operation]} {b}', 'read-expression')]
            for question, answer, category in pairs:
                rows.append(dict(image_id=image_id, group=group, image=path, split=split,
                                 question=question, answer=answer, category=category,
                                 source='kelus-generated-math-v1', operands=[a, b], operation=operation))
    write_rows(root, rows)
    summary = dict(images=len(hashes), rows=len(rows), per_operation=per_operation,
                   split_rule='Unseen expression groups; reversed commutative expressions stay together',
                   fonts='Sans for train; Serif for validation/test',
                   limitations='Printed arithmetic up to two-digit addition/subtraction and 12-times tables; no handwriting or word problems')
    (root / 'manifest.json').write_text(json.dumps(summary, indent=2))
    return rows
