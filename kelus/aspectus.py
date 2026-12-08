"""Kani Aspectus 1: looks at a picture and says what is in it. Trained from scratch with MLX on the Mac's GPU.

Pillow opens the picture (any format it reads), turns it upright from its EXIF tag, puts see-through parts on white
and squeezes the whole picture to a square of RGB pixels. The network reads those pixels:

    pixels -> 4 stride-2 3x3 convolutions (128 x 128 -> an 8 x 8 grid) -> 8 bidirectional transformer blocks
           -> label head: which Open Images things are in the picture (a probability each)
           -> caption decoder: 6 transformer blocks that attend to the picture grid and write a description

Every weight starts random; nothing is pretrained. Training pictures and descriptions are Open Images with Localized
Narratives (kelus/aspectus_data.py). Validation pictures pick checkpoints; test pictures are only read by `evaluate`.

    .venv/bin/python -m kelus.aspectus bench
    .venv/bin/python -m kelus.aspectus train --run training-runs/aspectus/run1
    .venv/bin/python -m kelus.aspectus look photo.jpg --model training-runs/aspectus/run1/best.safetensors
    .venv/bin/python -m kelus.aspectus evaluate --model training-runs/aspectus/run1/best.safetensors --split test
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import io
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
from PIL import Image, ImageOps

from .aspectus_data import OPEN_IMAGES, ROOT, SIZE as STORED_SIZE, download
from .tokenizer import BOS, EOS, PAD, from_dict

TOKENIZER = Path('data/big-v1/tokenizer.json')
DEFAULTS = {
    'image_size': 128, 'width': 384, 'heads': 6, 'encoder_layers': 8, 'decoder_layers': 6, 'max_tokens': 112,
    'classes': 1000, 'min_class_pictures': 150, 'label_weight': 0.05,
    'batch': 96, 'lr': 6e-4, 'min_lr_ratio': 0.05, 'warmup': 2000, 'steps': 50000, 'weight_decay': 0.05, 'clip': 1.0,
    'eval_every': 1000, 'eval_pictures': 2000, 'checkpoint_every': 500, 'seed': 2026, 'memory_gb': 12,
}


# ----------------------------------------------------------------------------------------------------------- model
class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def __call__(self, x, source, mask=None):
        b, t, d = x.shape
        s, h = source.shape[1], self.heads
        q = self.query(x).reshape(b, t, h, d // h).transpose(0, 2, 1, 3)
        k, v = mx.split(self.key_value(source), 2, axis=-1)
        k = k.reshape(b, s, h, d // h).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, h, d // h).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // h) ** -0.5, mask=mask)
        return self.out(o.transpose(0, 2, 1, 3).reshape(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def __call__(self, x):
        return self.down(nn.gelu(self.up(x)))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(width), Attention(width, heads)
        self.norm2, self.feed_forward = nn.LayerNorm(width), FeedForward(width)

    def __call__(self, x):
        y = self.norm1(x)
        x = x + self.attention(y, y)
        return x + self.feed_forward(self.norm2(x))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(width), Attention(width, heads)
        self.norm2, self.look = nn.LayerNorm(width), Attention(width, heads)
        self.norm3, self.feed_forward = nn.LayerNorm(width), FeedForward(width)

    def __call__(self, x, picture):
        y = self.norm1(x)
        x = x + self.attention(y, y, mask='causal')
        x = x + self.look(self.norm2(x), picture)
        return x + self.feed_forward(self.norm3(x))


class Aspectus(nn.Module):
    def __init__(self, config, vocab, classes):
        super().__init__()
        d, size = config['width'], config['image_size']
        if size % 16 or d % config['heads']:
            raise ValueError('image_size must be a multiple of 16 and width a multiple of heads')
        channels = [3, d // 8, d // 4, d // 2, d]
        self.convolutions = [nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1) for i in range(4)]
        self.convolution_norms = [nn.LayerNorm(channels[i + 1]) for i in range(3)]
        self.picture_position = mx.random.normal(((size // 16) ** 2, d)) * 0.02
        self.encoder = [EncoderBlock(d, config['heads']) for _ in range(config['encoder_layers'])]
        self.encoder_norm = nn.LayerNorm(d)
        self.label_norm = nn.LayerNorm(d)
        self.label_head = nn.Linear(d, classes)
        self.token = nn.Embedding(vocab, d)
        self.token.weight = mx.random.normal((vocab, d)) * 0.02
        self.token_position = mx.random.normal((config['max_tokens'] + 1, d)) * 0.02
        if config.get('styles'):  # Kaggle-trained Aspectus (kaggle/aspectus): which kind of description to write
            self.style = nn.Embedding(len(config['styles']), d)
        self.decoder = [DecoderBlock(d, config['heads']) for _ in range(config['decoder_layers'])]
        self.decoder_norm = nn.LayerNorm(d)

    def encode(self, pixels):
        """pixels: uint8 [batch, size, size, 3] -> picture tokens [batch, (size/16)^2, width]."""
        x = pixels.astype(mx.float32) / 127.5 - 1.0
        for i, convolution in enumerate(self.convolutions):
            x = convolution(x)
            if i < 3:
                x = nn.gelu(self.convolution_norms[i](x))
        b, h, w, d = x.shape
        x = x.reshape(b, h * w, d) + self.picture_position
        for block in self.encoder:
            x = block(x)
        return self.encoder_norm(x)

    def labels(self, picture):
        return self.label_head(self.label_norm(picture.mean(axis=1)))

    def decode(self, tokens, picture, style=None):
        x = self.token(tokens) + self.token_position[:tokens.shape[1]]
        if style is not None and 'style' in self:
            x = mx.concatenate([x[:, :1] + self.style(style)[:, None], x[:, 1:]], axis=1)
        for block in self.decoder:
            x = block(x, picture)
        return self.token.as_linear(self.decoder_norm(x))


def losses(model, pixels, tokens, labels, labelled, label_weight):
    picture = model.encode(pixels)
    logits = model.decode(tokens[:, :-1], picture)
    targets = tokens[:, 1:]
    keep = (targets != PAD).astype(mx.float32)
    caption = (nn.losses.cross_entropy(logits, targets) * keep).sum() / mx.maximum(keep.sum(), 1)
    per_picture = nn.losses.binary_cross_entropy(model.labels(picture), labels, with_logits=True, reduction='none').sum(axis=-1)
    label = (per_picture * labelled).sum() / mx.maximum(labelled.sum(), 1)
    return caption + label_weight * label, caption, label


# ------------------------------------------------------------------------------------------------------- pictures
def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def class_names():
    path = download(OPEN_IMAGES + 'v7/oidv7-class-descriptions.csv', ROOT / 'lists' / 'oidv7-class-descriptions.csv')
    with open(path, encoding='utf-8', newline='') as f:
        return {row['LabelName']: row['DisplayName'] for row in csv.DictReader(f)}


def choose_classes(config):
    """The most common human-verified labels on training pictures (all listed ones, not only those fetched yet)."""
    counts = Counter(label for row in read_jsonl(ROOT / 'lists' / 'train.jsonl') for label in row['labels'])
    names = class_names()
    pictures = sum(1 for _ in open(ROOT / 'lists' / 'train.jsonl'))
    chosen = [(label, count) for label, count in counts.most_common(config['classes']) if count >= config['min_class_pictures']]
    return {'labels': [label for label, _ in chosen], 'names': [names.get(label, label) for label, _ in chosen],
            'counts': [count for _, count in chosen], 'pictures': pictures}


def upright_square(image, size):
    """Pillow: EXIF rotation, see-through parts onto white, RGB, whole picture squeezed to size x size (uint8)."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ('RGBA', 'LA', 'PA') or (image.mode == 'P' and 'transparency' in image.info):
        image = image.convert('RGBA')
        background = Image.new('RGBA', image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)
    image = image.convert('RGB')
    if image.size != (STORED_SIZE, STORED_SIZE):
        image.draft('RGB', (STORED_SIZE * 2, STORED_SIZE * 2))
        image = image.resize((STORED_SIZE, STORED_SIZE), Image.Resampling.BICUBIC, reducing_gap=3.0)
    if size != STORED_SIZE:
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


class Pictures:
    """Stored pictures of one split joined with their descriptions and labels."""

    def __init__(self, split, classes):
        self.split, self.folder = split, ROOT / 'images' / split
        self.column = {label: i for i, label in enumerate(classes['labels'])}
        self.listed = {row['id']: row for row in read_jsonl(ROOT / 'lists' / f'{split}.jsonl')}
        self.files, self.lock = {}, threading.Lock()
        self.refresh()

    def refresh(self):
        """Re-read the index: a fetch may still be adding pictures while training runs."""
        rows = []
        for stored in read_jsonl(self.folder / 'index.jsonl') if (self.folder / 'index.jsonl').exists() else []:
            listed = self.listed.get(stored['id'])
            if listed:
                rows.append({**stored, 'captions': listed['captions'], 'labelled': bool(listed['labels']),
                             'columns': [self.column[label] for label in listed['labels'] if label in self.column]})
        rows.sort(key=lambda row: row['id'])
        self.rows = rows

    def jpeg(self, row):
        with self.lock:
            fd = self.files.get(row['shard'])
            if fd is None:
                fd = self.files[row['shard']] = os.open(self.folder / row['shard'], os.O_RDONLY)
        return os.pread(fd, row['length'], row['offset'])

    def pixels(self, row, size, rng=None):
        image = Image.open(io.BytesIO(self.jpeg(row)))
        image.load()
        if rng is not None:  # a mild random crop; no flips (descriptions say left and right) and no colour changes
            scale, aspect = rng.uniform(0.8, 1.0), rng.uniform(0.9, 1.1)
            w = min(STORED_SIZE, int(round(STORED_SIZE * math.sqrt(scale * aspect))))
            h = min(STORED_SIZE, int(round(STORED_SIZE * math.sqrt(scale / aspect))))
            x, y = rng.integers(0, STORED_SIZE - w + 1), rng.integers(0, STORED_SIZE - h + 1)
            image = image.resize((size, size), Image.Resampling.BILINEAR, box=(x, y, x + w, y + h))
        elif size != STORED_SIZE:
            image = image.resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(image.convert('RGB'), dtype=np.uint8)


BUCKETS = (32, 48, 64, 80, 96, 112, 128)


def caption_ids(tokenizer, text, length):
    """[BOS] description [EOS], cut to length + 1 tokens (a cut description has no EOS)."""
    ids = tokenizer.encode(text)
    return [BOS] + (ids[:length] if len(ids) >= length else ids + [EOS])


def pad(rows_of_ids, length):
    """Pad to the smallest bucket that fits, so the compiled step sees only a few shapes."""
    longest = max(len(ids) for ids in rows_of_ids)
    size = next((b + 1 for b in BUCKETS if b + 1 >= longest and b <= length), length + 1)
    return np.array([ids + [PAD] * (size - len(ids)) for ids in rows_of_ids], np.int32)


def make_batch(pictures, rows, texts, tokenizer, config, classes, pool, seeds=None):
    seeds = seeds if seeds is not None else [None] * len(rows)
    images = list(pool.map(lambda job: pictures.pixels(job[0], config['image_size'], None if job[1] is None else np.random.default_rng(job[1])),
                           zip(rows, seeds)))
    labels = np.zeros((len(rows), len(classes['labels'])), np.float32)
    for i, row in enumerate(rows):
        labels[i, row['columns']] = 1.0
    tokens = pad([caption_ids(tokenizer, text, config['max_tokens']) for text in texts], config['max_tokens'])
    labelled = np.array([row['labelled'] for row in rows], np.float32)
    return np.stack(images), tokens, labels, labelled


class Loader:
    """Background threads decode the next batches with Pillow while the GPU trains."""

    def __init__(self, pictures, tokenizer, config, classes, seed, epoch, position):
        self.pictures, self.tokenizer, self.config, self.classes = pictures, tokenizer, config, classes
        self.seed, self.epoch, self.position = seed, epoch, position
        self.pool = ThreadPoolExecutor(8)
        self.queue = queue.Queue(maxsize=6)
        self.stop = False
        self.order = self.shuffle()
        threading.Thread(target=self.fill, daemon=True).start()

    def shuffle(self):
        self.pictures.refresh()
        return np.random.default_rng([self.seed, self.epoch]).permutation(len(self.pictures.rows))

    def fill(self):
        """Batches of similar description length (sorted inside a window of 32 batches, then shuffled)."""
        batch, window = self.config['batch'], 32 * self.config['batch']
        while not self.stop:
            if self.position + batch > len(self.order):
                self.epoch, self.position = self.epoch + 1, 0
                self.order = self.shuffle()
            start = self.position
            end = min(len(self.order), start + window)
            end -= (end - start) % batch
            rng = np.random.default_rng([self.seed, self.epoch, start])
            rows = [self.pictures.rows[i] for i in self.order[start:end]]
            texts = [row['captions'][int(rng.integers(len(row['captions'])))] for row in rows]
            lengths = [len(self.tokenizer.encode(text)) for text in texts]
            ranked = sorted(range(len(rows)), key=lambda i: lengths[i])
            groups = [ranked[i:i + batch] for i in range(0, len(ranked), batch)]
            for group in (groups[i] for i in rng.permutation(len(groups))):
                if self.stop:
                    return
                seeds = rng.integers(0, 2 ** 31, size=len(group))
                made = make_batch(self.pictures, [rows[i] for i in group], [texts[i] for i in group], self.tokenizer,
                                  self.config, self.classes, self.pool, seeds)
                self.queue.put((made, self.epoch, end, len(self.order)))
            self.position = end

    def next(self):
        return self.queue.get()


# ------------------------------------------------------------------------------------------------------ describe
def describe(model, pixels, config, max_new=None, no_repeat=4, style=None):
    """Greedy descriptions for uint8 pictures [batch, size, size, 3]; a token n-gram is never repeated.
    style: a name from config['styles'] (Kaggle-trained models only), e.g. 'caption' or 'detailed'."""
    picture = model.encode(mx.array(pixels))
    count = len(pixels)
    styles = None
    if style is not None and config.get('styles'):
        styles = mx.array([config['styles'].index(style)] * count)
    tokens = [[BOS] for _ in range(count)]
    done = [False] * count
    for _ in range(max_new or config['max_tokens']):
        logits = np.array(model.decode(mx.array(np.array(tokens, np.int32)), picture, styles)[:, -1, :].astype(mx.float32))
        logits[:, [PAD, BOS]] = -np.inf
        for i in range(count):
            if done[i]:
                tokens[i].append(PAD)
                continue
            seq = tokens[i]
            if len(seq) >= no_repeat:
                prefix = tuple(seq[-(no_repeat - 1):])
                for j in range(len(seq) - no_repeat + 1):
                    if tuple(seq[j:j + no_repeat - 1]) == prefix:
                        logits[i, seq[j + no_repeat - 1]] = -np.inf
            pick = int(np.argmax(logits[i]))
            seq.append(pick)
            done[i] = pick == EOS
        if all(done):
            break
    return [[t for t in seq[1:] if t not in (PAD, EOS)][:seq[1:].index(EOS) if EOS in seq[1:] else None] for seq in tokens]


def average_precision(scores, truth):
    order = np.argsort(-scores)
    hits = truth[order]
    if hits.sum() == 0:
        return None
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def measure(model, pictures, rows, tokenizer, config, classes, pool, batch=64):
    """Caption loss (first description, no crop), label loss and label mean average precision on `rows`."""
    totals, scores, truths, labelled_rows = {'caption': 0.0, 'label': 0.0, 'pictures': 0, 'labelled': 0}, [], [], []
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        images, tokens, labels, labelled = make_batch(pictures, part, [row['captions'][0] for row in part], tokenizer, config, classes, pool)
        _, caption, label = losses(model, mx.array(images), mx.array(tokens), mx.array(labels), mx.array(labelled), config['label_weight'])
        picture = model.encode(mx.array(images))
        probability = mx.sigmoid(model.labels(picture))
        mx.eval(caption, label, probability)
        totals['caption'] += caption.item() * len(part)
        totals['label'] += label.item() * float(labelled.sum())
        totals['pictures'] += len(part)
        totals['labelled'] += float(labelled.sum())
        keep = labelled > 0
        scores.append(np.array(probability)[keep])
        truths.append(labels[keep])
    scores, truths = np.concatenate(scores), np.concatenate(truths)
    precisions = [ap for c in range(truths.shape[1]) if truths[:, c].sum() >= 5
                  for ap in [average_precision(scores[:, c], truths[:, c])] if ap is not None]
    return {'caption_loss': round(totals['caption'] / max(totals['pictures'], 1), 4),
            'label_loss': round(totals['label'] / max(totals['labelled'], 1), 3),
            'label_map': round(float(np.mean(precisions)), 4) if precisions else None, 'map_classes': len(precisions)}


# ------------------------------------------------------------------------------------------------------- training
def save_atomic(path, write):
    temp = path.with_name(path.stem + '.tmp' + path.suffix)
    write(str(temp))
    os.replace(temp, path)


def save_checkpoint(run, model, optimizer, progress):
    save_atomic(run / 'latest.safetensors', model.save_weights)
    state = dict(tree_flatten(optimizer.state))
    save_atomic(run / 'latest-optimizer.safetensors', lambda p: mx.save_safetensors(p, state))
    (run / 'progress.tmp').write_text(json.dumps(progress, indent=1))
    os.replace(run / 'progress.tmp', run / 'progress.json')


def schedule(config):
    warm = optim.linear_schedule(1e-7, config['lr'], config['warmup'])
    decay = optim.cosine_decay(config['lr'], config['steps'] - config['warmup'], config['lr'] * config['min_lr_ratio'])
    return optim.join_schedules([warm, decay], [config['warmup']])


def build(config, tokenizer, classes):
    mx.random.seed(config['seed'])
    model = Aspectus(config, tokenizer.vocab_size, len(classes['labels']))
    prior = np.clip(np.array(classes['counts'], np.float64) / classes['pictures'], 1e-5, 0.5)
    model.label_head.bias = mx.array(np.log(prior / (1 - prior)).astype(np.float32))  # start at each label's base rate
    return model


def train(args):
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    lock = open(run / 'run.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'{run} is already being trained by another process')
    if (run / 'config.json').exists():
        config = json.loads((run / 'config.json').read_text())
        config['steps'] = args.steps or config['steps']
        classes = json.loads((run / 'classes.json').read_text())
    else:
        config = {**DEFAULTS, **{k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}}
        classes = choose_classes(config)
        (run / 'classes.json').write_text(json.dumps(classes))
    (run / 'config.json').write_text(json.dumps(config, indent=1))
    mx.set_memory_limit(int(config['memory_gb'] * 2 ** 30))
    mx.set_cache_limit(int(2 * 2 ** 30))
    tokenizer = from_dict(json.loads(TOKENIZER.read_text()))
    model = build(config, tokenizer, classes)
    optimizer = optim.AdamW(learning_rate=schedule(config), betas=[0.9, 0.98], weight_decay=config['weight_decay'])
    progress = {'step': 0, 'epoch': 0, 'position': 0, 'pictures_seen': 0, 'best': None, 'hours': 0.0}
    if (run / 'latest.safetensors').exists():
        model.load_weights(str(run / 'latest.safetensors'))
        optimizer.init(model.trainable_parameters())
        optimizer.state = tree_unflatten(list(mx.load(str(run / 'latest-optimizer.safetensors')).items()))
        progress = json.loads((run / 'progress.json').read_text())
        print(f"resumed at step {progress['step']:,}", flush=True)
    parameters = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"Kani Aspectus 1: {parameters / 1e6:.1f}M parameters, {len(classes['labels'])} labels, config {json.dumps(config)}", flush=True)

    train_pictures = Pictures('train', classes)
    validation = Pictures('validation', classes)
    held = validation.rows[:config['eval_pictures']]
    if len(train_pictures.rows) < config['batch'] * 10 or len(held) < 200:
        raise SystemExit(f'Too few stored pictures: {len(train_pictures.rows)} train, {len(held)} validation. Run kelus.aspectus_data fetch.')
    loader = Loader(train_pictures, tokenizer, config, classes, config['seed'], progress['epoch'], progress['position'])
    pool = ThreadPoolExecutor(8)
    state = [model.state, optimizer.state]
    value_and_grad = nn.value_and_grad(model, lambda m, *a: losses(m, *a, config['label_weight']))

    @partial(mx.compile, inputs=state, outputs=state)
    def step(images, tokens, labels, labelled):
        (loss, caption, label), grads = value_and_grad(model, images, tokens, labels, labelled)
        grads, norm = optim.clip_grad_norm(grads, config['clip'])
        optimizer.update(model, grads)
        return loss, caption, label, norm

    started, window, last_save = time.time(), time.time(), time.time()
    hours_before = progress['hours']
    sums = {'loss': 0.0, 'caption': 0.0, 'label': 0.0, 'norm': 0.0, 'count': 0}
    metrics = open(run / 'metrics.jsonl', 'a')
    stop_file = run / 'STOP'
    while progress['step'] < config['steps']:
        (images, tokens, labels, labelled), epoch, position, epoch_size = loader.next()
        loss, caption, label, norm = step(mx.array(images), mx.array(tokens), mx.array(labels), mx.array(labelled))
        mx.eval(state, loss, caption, label, norm)
        progress['step'] += 1
        progress['epoch'], progress['position'] = epoch, position
        progress['pictures_seen'] += len(images)
        for key, value in (('loss', loss), ('caption', caption), ('label', label), ('norm', norm)):
            sums[key] += value.item()
        sums['count'] += 1
        if not math.isfinite(loss.item()):
            raise SystemExit(f'loss became {loss.item()} at step {progress["step"]}; not saving')
        if progress['step'] % 50 == 0:
            rate = sums['count'] * config['batch'] / (time.time() - window)
            row = {'step': progress['step'], 'epoch': epoch, 'epoch_pictures': epoch_size,
                   **{k: round(sums[k] / sums['count'], 4) for k in ('loss', 'caption', 'label', 'norm')},
                   'lr': float(optimizer.learning_rate.item()), 'pictures_per_second': round(rate, 1),
                   'hours_left': round((config['steps'] - progress['step']) * config['batch'] / max(rate, 1e-9) / 3600, 2)}
            print(json.dumps(row), flush=True)
            metrics.write(json.dumps({**row, 'time': time.time()}) + '\n')
            metrics.flush()
            (run / 'status.json').write_text(json.dumps({**row, 'state': 'running', 'updated': time.time()}))
            sums, window = {'loss': 0.0, 'caption': 0.0, 'label': 0.0, 'norm': 0.0, 'count': 0}, time.time()
        evaluate_now = progress['step'] % config['eval_every'] == 0 or progress['step'] == config['steps']
        if evaluate_now:
            scores = measure(model, validation, held, tokenizer, config, classes, pool)
            samples = held[:8]
            images = np.stack([validation.pixels(row, config['image_size']) for row in samples])
            written = [tokenizer.decode(ids) for ids in describe(model, images, config)]
            with open(run / 'samples.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': progress['step'], 'samples': [{'id': row['id'], 'said': text, 'person': row['captions'][0]}
                                                                         for row, text in zip(samples, written)]}, ensure_ascii=False) + '\n')
            better = progress['best'] is None or scores['caption_loss'] < progress['best']['caption_loss']
            print(json.dumps({'step': progress['step'], 'validation': scores, 'best': better, 'example': written[0][:200]}), flush=True)
            metrics.write(json.dumps({'step': progress['step'], 'validation': scores, 'time': time.time()}) + '\n')
            metrics.flush()
            if better:
                progress['best'] = {'step': progress['step'], **scores}
                save_atomic(run / 'best.safetensors', model.save_weights)
        if evaluate_now or time.time() - last_save > 600 or progress['step'] % config['checkpoint_every'] == 0 or stop_file.exists():
            progress['hours'] = round(hours_before + (time.time() - started) / 3600, 3)
            save_checkpoint(run, model, optimizer, progress)
            last_save = time.time()
        if stop_file.exists():
            stop_file.unlink()
            print(f"stopped by {stop_file} at step {progress['step']:,}; checkpoint saved", flush=True)
            break
    loader.stop = True
    state_name = 'complete' if progress['step'] >= config['steps'] else 'stopped'
    (run / 'status.json').write_text(json.dumps({'step': progress['step'], 'state': state_name, 'best': progress['best'], 'updated': time.time()}))
    print(f'{state_name} at step {progress["step"]:,}; best {progress["best"]}', flush=True)


# ------------------------------------------------------------------------------------------------- using a model
def load_model(path):
    run = Path(path).parent
    config = json.loads((run / 'config.json').read_text())
    classes = json.loads((run / 'classes.json').read_text())
    tokenizer = from_dict(json.loads(TOKENIZER.read_text()))
    model = Aspectus(config, tokenizer.vocab_size, len(classes['labels']))
    model.load_weights(str(path))
    model.eval()
    return model, config, classes, tokenizer


def look(args):
    model, config, classes, tokenizer = load_model(args.model)
    results = []
    for path in args.pictures:
        with Image.open(path) as image:
            pixels = upright_square(image, config['image_size'])
        style = args.style if config.get('styles') else None
        said = tokenizer.decode(describe(model, pixels[None], config, style=style)[0])
        probability = np.array(mx.sigmoid(model.labels(model.encode(mx.array(pixels[None])))))[0]
        top = [(classes['names'][i], round(float(probability[i]), 3)) for i in np.argsort(-probability)[:args.top] if probability[i] >= args.threshold]
        results.append({'picture': str(path), 'description': said, 'things': top})
    print(json.dumps(results, indent=1, ensure_ascii=False))


def evaluate(args):
    model, config, classes, tokenizer = load_model(args.model)
    pictures = Pictures(args.split, classes)
    rows = pictures.rows[:args.pictures]
    pool = ThreadPoolExecutor(8)
    scores = measure(model, pictures, rows, tokenizer, config, classes, pool)
    said = []
    for start in range(0, min(len(rows), args.describe), 32):
        part = rows[start:start + 32]
        images = np.stack([pictures.pixels(row, config['image_size']) for row in part])
        said += [tokenizer.decode(ids) for ids in describe(model, images, config)]
    report = {'model': str(args.model), 'split': args.split, 'pictures': len(rows), **scores,
              'examples': [{'id': row['id'], 'said': text, 'person': row['captions'][0]} for row, text in zip(rows, said)]}
    out = Path(args.out or Path(args.model).with_suffix(f'.{args.split}.json'))
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != 'examples'}), f'-> {out}')


def bench(args):
    """Training speed on random pixels and tokens, to pick the size before a long run."""
    config = {**DEFAULTS, **{k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}}
    mx.set_memory_limit(int(config['memory_gb'] * 2 ** 30))
    tokenizer = from_dict(json.loads(TOKENIZER.read_text()))
    classes = {'labels': list(range(config['classes'])), 'counts': [100] * config['classes'], 'pictures': 100000}
    model = build(config, tokenizer, classes)
    optimizer = optim.AdamW(learning_rate=1e-4, weight_decay=config['weight_decay'])
    state = [model.state, optimizer.state]
    value_and_grad = nn.value_and_grad(model, lambda m, *a: losses(m, *a, config['label_weight']))

    @partial(mx.compile, inputs=state, outputs=state)
    def step(images, tokens, labels, labelled):
        (loss, caption, label), grads = value_and_grad(model, images, tokens, labels, labelled)
        grads, norm = optim.clip_grad_norm(grads, config['clip'])
        optimizer.update(model, grads)
        return loss

    b, s = config['batch'], config['image_size']
    rng = np.random.default_rng(0)
    images = mx.array(rng.integers(0, 256, (b, s, s, 3), dtype=np.uint8))
    tokens = mx.array(rng.integers(300, tokenizer.vocab_size, (b, config['max_tokens'] + 1)).astype(np.int32))
    labels = mx.array((rng.random((b, config['classes'])) < 0.01).astype(np.float32))
    labelled = mx.ones((b,))
    for i in range(args.repeats + 3):
        if i == 3:
            mx.synchronize()
            began = time.time()
        loss = step(images, tokens, labels, labelled)
        mx.eval(state, loss)
    seconds = (time.time() - began) / args.repeats
    parameters = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(json.dumps({'parameters_m': round(parameters / 1e6, 1), 'batch': b, 'image_size': s, 'seconds_per_step': round(seconds, 3),
                      'pictures_per_second': round(b / seconds, 1), 'peak_gb': round(mx.get_peak_memory() / 2 ** 30, 2), 'loss': loss.item()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'bench'):
        p = sub.add_parser(name)
        for key, value in DEFAULTS.items():
            p.add_argument('--' + key.replace('_', '-'), dest=key, type=type(value))
        if name == 'train':
            p.add_argument('--run', required=True)
        else:
            p.add_argument('--repeats', type=int, default=10)
    p = sub.add_parser('look')
    p.add_argument('pictures', nargs='+')
    p.add_argument('--model', required=True)
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--threshold', type=float, default=0.2)
    p.add_argument('--style', default='caption', help='Kaggle-trained models: narrative, short, detailed, caption or prompt')
    p = sub.add_parser('evaluate')
    p.add_argument('--model', required=True)
    p.add_argument('--split', default='validation', choices=['validation', 'test'])
    p.add_argument('--pictures', type=int, default=4000)
    p.add_argument('--describe', type=int, default=200)
    p.add_argument('--out')
    args = parser.parse_args()
    {'train': train, 'bench': bench, 'look': look, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
