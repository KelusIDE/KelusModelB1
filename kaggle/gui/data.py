"""Coordinate-preserving screenshots and assistant-only payload examples."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from actions import compact, payload, prompt


def letterbox(image, size):
    image = image.convert('RGB')
    w, h = image.size
    ratio = min(size / w, size / h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (size - rw) // 2, (size - rh) // 2
    out = Image.new('RGB', (size, size), 'white')
    out.paste(image.resize((rw, rh), Image.Resampling.LANCZOS), (left, top))
    return out, dict(size=size, width=w, height=h, resized=[rw, rh], pad=[left, top])


def to_canvas(point, transform):
    return [(v * span + pad) / transform['size'] for v, span, pad in zip(point, transform['resized'], transform['pad'])]


def from_canvas(point, transform):
    result = [(v * transform['size'] - pad) / span for v, span, pad in zip(point, transform['resized'], transform['pad'])]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in result):
        raise ValueError('Predicted point lies in image padding')
    return result


def point_labels(action, transform):
    points, mask = np.zeros((2, 2), np.float32), np.zeros(2, np.float32)
    for i, key in enumerate(('point', 'to')):
        if key in action:
            points[i], mask[i] = to_canvas(action[key], transform), 1
    return points, mask


def pack(tokenizer, row, length):
    history = list(row.get('history', []))
    tail = tokenizer.encode(' ' + compact(payload(row['action']))) + [258]
    while True:
        lead = [257] + tokenizer.encode(prompt(row['instruction'], history))
        if len(lead) + len(tail) <= length + 1:
            break
        if not history:
            raise ValueError('Instruction and payload exceed context')
        history.pop(0)
    tokens = lead + tail
    mask = [0] * len(lead) + [1] * len(tail)
    padding = length + 1 - len(tokens)
    return (np.asarray(tokens + [256] * padding, np.int64),
            np.asarray(mask[1:] + [0] * padding, np.float32), len(lead) - 1)


def isolate(rows):
    """Reserve tasks, then remove exact screenshot overlap across splits/sources."""
    test_hashes = {r['image_hash'] for r in rows if r['split'] in ('test', 'benchmark')}
    validation_hashes = {r['image_hash'] for r in rows if r['split'] == 'validation'}
    kept, seen = [], set()
    for row in rows:
        if row['split'] == 'train' and row['image_hash'] in test_hashes | validation_hashes:
            continue
        if row['split'] == 'validation' and row['image_hash'] in test_hashes:
            continue
        key = (row['image_hash'], row['instruction'], compact(row['action']), row['split'])
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


class Writer:
    def __init__(self, root, size):
        self.root, self.size, self.rows = Path(root), size, []
        (self.root / 'images').mkdir(parents=True, exist_ok=True)

    def add(self, image, instruction, action, task_id, split, source, history=(), bbox=None):
        image = image.convert('RGB')
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        out, transform = letterbox(image, self.size)
        name = f'images/{digest}.jpg'
        if not (self.root / name).exists():
            out.save(self.root / name, quality=94)
        self.rows.append(dict(image=name, image_hash=digest, instruction=instruction, action=action,
                              task_id=task_id, split=split, source=source, history=list(history),
                              transform=transform, bbox=bbox))

    def finish(self):
        rows = isolate(self.rows)
        with (self.root / 'index.jsonl').open('w') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
        return rows
