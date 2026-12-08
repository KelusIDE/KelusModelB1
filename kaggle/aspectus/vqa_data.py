import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

QUESTION_FORMAT = 'question-answer-v1'


def prefix(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('A nonempty image question is required')
    return f'Question: {question.strip()}\nAnswer:'


def pack(tokenizer, question, answer, length):
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('An answer is required')
    lead = [257] + tokenizer.encode(prefix(question))
    tail = tokenizer.encode(' ' + answer.strip()) + [258]
    if len(lead) + len(tail) > length + 1:
        raise ValueError('Image question and answer exceed the context; do not truncate the answer')
    tokens = lead + tail
    mask = [0] * len(lead) + [1] * len(tail)
    tokens += [256] * (length + 1 - len(tokens))
    mask += [0] * (length + 1 - len(mask))
    return np.asarray(tokens, np.int64), np.asarray(mask[1:], np.float32)


def split_for(image_id):
    value = int(hashlib.sha256(str(image_id).encode()).hexdigest()[:8], 16) % 100
    return 'test' if value < 5 else 'validation' if value < 10 else 'train'


def pixels(image, size):
    image = ImageOps.exif_transpose(image).convert('RGB')
    return np.asarray(ImageOps.pad(image, (size, size), Image.Resampling.LANCZOS, color='white'), np.uint8).copy()


def font(size, heldout=False):
    names = (['/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf', '/System/Library/Fonts/Supplemental/Times New Roman.ttf']
             if heldout else ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf'])
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def worksheets(root, count=4000, size=160):
    root = Path(root)
    (root / 'worksheets').mkdir(parents=True, exist_ok=True)
    rows, images = [], {}
    for i in range(count):
        image_id = f'worksheet-{i}'
        split = split_for(image_id)
        rng = random.Random(29017 + i)
        image = Image.new('RGB', (size, size), 'white')
        draw = ImageDraw.Draw(image)
        heldout = split != 'train'
        offset = 8 if heldout else 0
        kind = i % 4
        if kind == 0:
            a, b = rng.randrange(1, 50), rng.randrange(1, 50)
            op = rng.choice(['+', '-'])
            a, b = (max(a, b), min(a, b)) if op == '-' else (a, b)
            expression = f'{a} {op} {b}'
            draw.text((12, 55 + offset), expression + ' = ?', fill='black', font=font(23, heldout))
            answer = a + b if op == '+' else a - b
            pairs = [('Solve the problem in the image.', f'{expression} = {answer}.'),
                     ('What is the first number?', str(a)), ('What is the second number?', str(b))]
        elif kind == 1:
            n = rng.randrange(1, 10)
            color = rng.choice(['red', 'blue', 'green'])
            shape = rng.choice(['circles', 'squares'])
            for j in range(n):
                x, y = 20 + j % 3 * 42, 18 + j // 3 * 42 + offset
                box = (x, y, x + 22, y + 22)
                (draw.ellipse if shape == 'circles' else draw.rectangle)(box, fill=color)
            pairs = [('How many shapes are there?', str(n)), ('What color are the shapes?', color),
                     ('What shape is shown?', shape)]
        elif kind == 2:
            a, b, c = rng.sample(range(1, 10), 3)
            for j, value in enumerate([a, b, c]):
                x = 20 + 44 * j
                draw.rectangle((x, 120 - value * 10, x + 24, 120), fill='blue')
                draw.text((x + 4, 126), 'ABC'[j], fill='black', font=font(16, heldout))
            pairs = [('Which bar is tallest?', 'ABC'[np.argmax([a, b, c])]),
                     ('Which bar is shortest?', 'ABC'[np.argmin([a, b, c])])]
        else:
            word = rng.choice(['cat', 'dog', 'sun', 'moon', 'book', 'tree', 'apple', 'water'])
            draw.text((12, 55 + offset), word, fill='black', font=font(28, heldout))
            pairs = [('Read the word in the image.', word), ('How many letters are in the word?', str(len(word)))]
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        path = f'worksheets/{i}.png'
        if digest in images:
            image_id, split, path = images[digest]
        else:
            images[digest] = (image_id, split, path)
            image.save(root / path)
        for question, answer in pairs:
            rows.append(dict(image_id=image_id, image=path, split=split, source='kelus-generated-practice',
                             question=question, answer=answer, category=['arithmetic', 'shapes', 'chart', 'reading'][kind]))
    return rows


def write_rows(root, rows):
    root = Path(root)
    seen = {}
    for row in rows:
        previous = seen.setdefault(row['image_id'], row['split'])
        if previous != row['split']:
            raise ValueError('An image occurs in multiple splits')
    (root / 'index.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
