"""Kani Aspectus on Kaggle (PyTorch, both T4s): kelus/aspectus.py's picture describer, larger, on broad pictures.

The network is the Mac one (4 stride-2 convolutions -> picture grid -> transformer encoder -> label head + caption
decoder that looks at the grid) plus a style embedding added at the first decoder position, which says which kind of
description to write (narrative, short, detailed, caption, prompt; see build_data.py). Every weight starts random.
Weights are exported with kelus/aspectus.py's names and layouts (MLX), so `python -m kelus.aspectus look` runs them.

Inputs (attached on Kaggle, found anywhere under --input):
    hashtagpro/kani-aspectus-openimages   Open Images + Localized Narratives (train, validation), labels, classes.json
    kani-aspectus-data output             aspectus-data/<source>/index.jsonl + shards (build_data.py)
    hashtagpro/kani-aspectus-code         this file, tokenizer.py, tokenizer.json
Validation rows (first ones by id, per source and style) pick best.safetensors; test rows are never read here.

    torchrun --nproc_per_node 2 kani_aspectus.py train --input /kaggle/input --folder /kaggle/working/aspectus
    python kani_aspectus.py train --input <folder> --folder <folder> --device cpu --width 64 ...   # a small local check
A stopped session continues from checkpoint.pt when this kernel's earlier output is attached.
"""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import functools
import glob
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))  # tokenizer.py sits next to this file
from tokenizer import BOS, EOS, PAD, from_dict  # noqa: E402

STORED = 160
STYLES = ['narrative', 'short', 'detailed', 'caption', 'prompt']
DEFAULTS = {
    'image_size': 160, 'width': 512, 'heads': 8, 'encoder_layers': 12, 'decoder_layers': 8, 'max_tokens': 160,
    'label_weight': 0.05, 'batch': 64, 'lr': 5e-4, 'min_lr_ratio': 0.05, 'warmup': 2000, 'steps': 120000,
    'weight_decay': 0.05, 'clip': 1.0, 'eval_every': 2000, 'eval_pictures': 400, 'seed': 2026,
    'source_weights': {'openimages': 1.0, 'coco': 1.0, 'docci': 3.0, 'pd12m': 1.0, 'diffusiondb': 1.0, 'megalith': 1.0},
    'styles': STYLES,
}
HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------------------------------------- model
class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, source, causal=False):
        b, t, d = x.shape
        s, h = source.shape[1], self.heads
        q = self.query(x).view(b, t, h, d // h).transpose(1, 2)
        k, v = self.key_value(source).chunk(2, dim=-1)
        k = k.reshape(b, s, h, d // h).transpose(1, 2)
        v = v.reshape(b, s, h, d // h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.out(o.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(width), Attention(width, heads)
        self.norm2, self.feed_forward = nn.LayerNorm(width), FeedForward(width)

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.attention(y, y)
        return x + self.feed_forward(self.norm2(x))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(width), Attention(width, heads)
        self.norm2, self.look = nn.LayerNorm(width), Attention(width, heads)
        self.norm3, self.feed_forward = nn.LayerNorm(width), FeedForward(width)

    def forward(self, x, picture):
        y = self.norm1(x)
        x = x + self.attention(y, y, causal=True)
        x = x + self.look(self.norm2(x), picture)
        return x + self.feed_forward(self.norm3(x))


class Aspectus(nn.Module):
    def __init__(self, config, vocab, classes):
        super().__init__()
        d, size = config['width'], config['image_size']
        if size % 16 or d % config['heads']:
            raise ValueError('image_size must be a multiple of 16 and width a multiple of heads')
        channels = [3, d // 8, d // 4, d // 2, d]
        self.convolutions = nn.ModuleList(nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1) for i in range(4))
        self.convolution_norms = nn.ModuleList(nn.LayerNorm(channels[i + 1]) for i in range(3))
        self.picture_position = nn.Parameter(torch.randn((size // 16) ** 2, d) * 0.02)
        self.encoder = nn.ModuleList(EncoderBlock(d, config['heads']) for _ in range(config['encoder_layers']))
        self.encoder_norm = nn.LayerNorm(d)
        self.label_norm = nn.LayerNorm(d)
        self.label_head = nn.Linear(d, classes)
        self.token = nn.Embedding(vocab, d)
        nn.init.normal_(self.token.weight, std=0.02)
        self.token_position = nn.Parameter(torch.randn(config['max_tokens'] + 1, d) * 0.02)
        self.style = nn.Embedding(len(config['styles']), d)
        nn.init.normal_(self.style.weight, std=0.02)
        self.decoder = nn.ModuleList(DecoderBlock(d, config['heads']) for _ in range(config['decoder_layers']))
        self.decoder_norm = nn.LayerNorm(d)

    def encode(self, pixels):
        """uint8 [batch, size, size, 3] -> picture tokens [batch, (size/16)^2, width]."""
        x = pixels.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        for i, convolution in enumerate(self.convolutions):
            x = convolution(x)
            if i < 3:
                x = F.gelu(self.convolution_norms[i](x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        x = x.flatten(2).transpose(1, 2) + self.picture_position
        for block in self.encoder:
            x = block(x)
        return self.encoder_norm(x)

    def labels(self, picture):
        return self.label_head(self.label_norm(picture.mean(dim=1)))

    def decode(self, tokens, picture, style):
        x = self.token(tokens) + self.token_position[:tokens.shape[1]]
        x = torch.cat([x[:, :1] + self.style(style)[:, None], x[:, 1:]], dim=1)
        for block in self.decoder:
            x = block(x, picture)
        return self.decoder_norm(x) @ self.token.weight.t()

    def forward(self, pixels, tokens, style, labels, labelled):
        picture = self.encode(pixels)
        logits = self.decode(tokens[:, :-1], picture, style).float()
        targets = tokens[:, 1:]
        keep = (targets != PAD).float()
        per_token = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction='none').view_as(keep)
        caption = (per_token * keep).sum() / keep.sum().clamp(min=1)
        per_picture = F.binary_cross_entropy_with_logits(self.labels(picture).float(), labels, reduction='none').sum(-1)
        label = (per_picture * labelled).sum() / labelled.sum().clamp(min=1)
        return caption, label, per_token, keep


def mlx_weights(model):
    """kelus/aspectus.py names; MLX convolution weights are [out, height, width, in]."""
    out = {}
    for name, value in model.state_dict().items():
        value = value.detach().float().cpu()
        if name.startswith('convolutions.') and name.endswith('.weight'):
            value = value.permute(0, 2, 3, 1)
        out[name] = value.contiguous().numpy()
    return out


def read_safetensors(path):
    data = Path(path).read_bytes()
    size = struct.unpack('<Q', data[:8])[0]
    header = json.loads(data[8:8 + size])
    return {name: np.frombuffer(data, '<f4', (info['data_offsets'][1] - info['data_offsets'][0]) // 4,
                                8 + size + info['data_offsets'][0]).reshape(info['shape'])
            for name, info in header.items() if name != '__metadata__'}


def save_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name in sorted(tensors):
        blob = np.ascontiguousarray(tensors[name], dtype=np.float32).tobytes()
        header[name] = {'dtype': 'F32', 'shape': list(tensors[name].shape), 'data_offsets': [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    text = json.dumps(header).encode('utf-8')
    text += b' ' * (-len(text) % 8)
    temp = Path(str(path) + '.tmp')
    with open(temp, 'wb') as f:
        f.write(struct.pack('<Q', len(text)))
        f.write(text)
        for blob in blobs:
            f.write(blob)
    os.replace(temp, path)


# ------------------------------------------------------------------------------------------------------- pictures
class Source:
    """One source's pictures: locations in numpy arrays and per-row JSON (captions, label columns) in one byte blob,
    so DataLoader workers share it without copying. Rows are added one at a time (millions of pictures: no per-row
    Python objects are kept); test rows are never kept."""

    def __init__(self, name):
        self.name, self.shards = name, []
        self.validation_ids = {}  # row number -> picture id, validation rows only (they are picked by id)
        self._split, self._shard, self._offset, self._length = array('b'), array('i'), array('q'), array('i')
        self._chars, self._ends, self._meta = array('i'), array('q', [0]), io.BytesIO()

    def add(self, row, shard):
        split = {'train': 0, 'validation': 1, 'test': 2}[row['split']]
        chars = [0] * len(STYLES)  # mean characters per style; 0 = none
        for style, texts in row['captions'].items():
            if style in STYLES and texts:
                chars[STYLES.index(style)] = max(1, int(sum(map(len, texts)) / len(texts)))
        if split == 2 or not any(chars):
            return
        if split == 1:
            self.validation_ids[len(self._split)] = row['id']
        self._split.append(split)
        self._shard.append(shard)
        self._offset.append(row['offset'])
        self._length.append(row['length'])
        self._chars.extend(chars)
        self._meta.write(json.dumps({'c': row['captions'], 'l': row.get('columns', []), 'y': int(row.get('labelled', False))},
                                    ensure_ascii=False).encode('utf-8'))
        self._ends.append(self._meta.tell())

    def finish(self):
        self.split = np.frombuffer(self._split, np.int8).copy()
        self.shard = np.frombuffer(self._shard, np.int32).copy()
        self.offset = np.frombuffer(self._offset, np.int64).copy()
        self.length = np.frombuffer(self._length, np.int32).copy()
        self.style_chars = np.frombuffer(self._chars, np.int32).reshape(-1, len(STYLES)).copy()
        self.meta_offsets = np.frombuffer(self._ends, np.int64).copy()
        self.meta = np.frombuffer(self._meta.getbuffer(), np.uint8).copy()
        del self._split, self._shard, self._offset, self._length, self._chars, self._ends, self._meta
        return self

    def __len__(self):
        return len(self.split)

    def info(self, i):
        return json.loads(self.meta[self.meta_offsets[i]:self.meta_offsets[i + 1]].tobytes())


def find(root, pattern):
    return sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))


def base_name(folder_name):
    """Parts of one source built by separate kernels (megalith1..4, pd12m2..3) train as one source."""
    return re.sub(r'\d+$', '', folder_name) or folder_name


def load_sources(root, classes):
    sources = []
    column = {label: i for i, label in enumerate(classes['labels'])}
    for index in find(root, 'train-index.jsonl'):  # Open Images, uploaded from the Mac
        folder = Path(index).parent
        if not (folder / 'classes.json').exists():
            continue
        source, shard_names = Source('openimages'), {}
        for split in ('train', 'validation'):
            listed = {}
            for line in open(folder / f'{split}.jsonl', encoding='utf-8'):
                row = json.loads(line)
                listed[row['id']] = row
            for line in open(folder / f'{split}-index.jsonl', encoding='utf-8'):
                stored = json.loads(line)
                row = listed.get(stored['id'])
                if not row:
                    continue
                path = str(folder / f"{split}-{stored['shard']}")
                source.add({'id': row['id'], 'split': split, 'offset': stored['offset'], 'length': stored['length'],
                            'captions': {'narrative': row['captions']},
                            'columns': [column[label] for label in row['labels'] if label in column], 'labelled': bool(row['labels'])},
                           shard_names.setdefault(path, len(shard_names)))
        source.shards = list(shard_names)
        sources.append(source.finish())
        break
    merged, seen = {}, {}
    for index in find(root, 'index.jsonl'):  # build_data.py output: aspectus-data/<source>/index.jsonl
        folder = Path(index).parent
        if folder.parent.name != 'aspectus-data':
            continue
        name = base_name(folder.name)
        source = merged.setdefault(name, Source(name))
        ids = seen.setdefault(name, set())  # parts may overlap at their edges; a picture trains once
        numbers = {}
        for line in open(index, encoding='utf-8'):
            row = json.loads(line)
            key = hash(row['id'])
            if key in ids:
                continue
            ids.add(key)
            shard = numbers.get(row['shard'])
            if shard is None:
                shard = numbers[row['shard']] = len(source.shards)
                source.shards.append(str(folder / row['shard']))
            source.add(row, shard)
    seen.clear()
    sources += [source.finish() for source in merged.values() if len(source._split)]
    return sources


class Pictures(torch.utils.data.Dataset):
    """A spec (source, row, style, seed, first) -> pixels, caption tokens, style, labels.

    Attached Kaggle outputs sit on a network disk where one small read waits ~0.1 s, so a whole batch is read at once
    by `threads` threads (__getitems__, which the DataLoader calls with a batch) before the pictures are decoded.
    Validation pictures (seed < 0) are kept after their first read."""

    def __init__(self, sources, tokenizer, config, classes, threads=64):
        self.sources, self.tokenizer, self.config, self.classes = sources, tokenizer, config, len(classes)
        self.files, self.threads, self.kept = {}, threads, {}
        self.pool, self.pool_pid, self.lock = None, None, threading.Lock()

    def jpeg(self, spec):
        source, i = self.sources[spec[0]], spec[1]
        if spec[3] < 0 and (spec[0], i) in self.kept:
            return self.kept[spec[0], i]
        key = (spec[0], int(source.shard[i]))
        fd = self.files.get(key)
        if fd is None:
            with self.lock:
                fd = self.files.get(key)
                if fd is None:
                    fd = self.files[key] = os.open(source.shards[source.shard[i]], os.O_RDONLY)
        data = os.pread(fd, int(source.length[i]), int(source.offset[i]))
        if spec[3] < 0:
            self.kept[spec[0], i] = data
        return data

    def __getstate__(self):  # a worker started by spawn or forkserver opens its own files and threads
        return {**self.__dict__, 'pool': None, 'pool_pid': None, 'lock': None, 'files': {}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = threading.Lock()

    def read_all(self, specs):
        if self.pool is None or self.pool_pid != os.getpid():  # a DataLoader worker does not inherit live threads
            self.pool, self.pool_pid, self.lock, self.files = ThreadPoolExecutor(self.threads), os.getpid(), threading.Lock(), {}
        return list(self.pool.map(self.jpeg, specs))

    def pixels(self, data, rng=None):
        size = self.config['image_size']
        image = Image.open(io.BytesIO(data)).convert('RGB')
        if rng is not None:  # mild random crop; no flips (descriptions say left/right) and no colour changes
            scale, aspect = rng.uniform(0.8, 1.0), rng.uniform(0.9, 1.1)
            w = min(STORED, int(round(STORED * math.sqrt(scale * aspect))))
            h = min(STORED, int(round(STORED * math.sqrt(scale / aspect))))
            x, y = int(rng.integers(0, STORED - w + 1)), int(rng.integers(0, STORED - h + 1))
            image = image.resize((size, size), Image.Resampling.BILINEAR, box=(x, y, x + w, y + h))
        elif image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.uint8)

    def caption_ids(self, text):
        ids = self.tokenizer.encode(text)
        length = self.config['max_tokens']
        return [BOS] + (ids[:length] if len(ids) >= length else ids + [EOS])

    def __getitem__(self, spec):
        return self.item(spec, self.jpeg(spec))

    def __getitems__(self, specs):
        return [self.item(spec, data) for spec, data in zip(specs, self.read_all(specs))]

    def item(self, spec, data):
        s, i, style, seed, first = spec
        source = self.sources[s]
        info = source.info(i)
        rng = np.random.default_rng(seed) if seed >= 0 else None
        texts = info['c'][STYLES[style]]
        text = texts[0] if first else texts[int(rng.integers(len(texts)))]
        labels = np.zeros(self.classes, np.float32)
        labels[info['l']] = 1.0
        return self.pixels(data, rng), self.caption_ids(text), style, labels, float(info['y'])


def collate(items, limit=None):
    longest = max(len(item[1]) for item in items)
    longest = min(longest + (-longest % 8), limit or 10 ** 9)  # a multiple of 8, never past the position table
    tokens = np.full((len(items), longest), PAD, np.int64)
    for row, item in enumerate(items):
        tokens[row, :len(item[1])] = item[1]
    return (torch.from_numpy(np.stack([item[0] for item in items])), torch.from_numpy(tokens),
            torch.tensor([item[2] for item in items]), torch.from_numpy(np.stack([item[3] for item in items])),
            torch.tensor([item[4] for item in items], dtype=torch.float32))


def epoch_batches(sources, config, epoch, global_batch):
    """All training specs of one epoch, [batches, global_batch, 5] (source, row, style, seed, first), each batch of
    similar description length. The same seed and epoch give the same order, so a session resumes mid-epoch."""
    rng = np.random.default_rng([config['seed'], epoch])
    parts = []
    for s, source in enumerate(sources):
        rows = np.flatnonzero(source.split == 0)
        weight = config['source_weights'].get(source.name, 1.0)
        picked = np.concatenate([rows] * int(weight) + [rng.choice(rows, int(len(rows) * (weight % 1)), replace=False)])
        chars = source.style_chars[picked]
        style = np.argmax((chars > 0) * rng.random(chars.shape), axis=1)  # one of the styles this picture has
        part = np.zeros((len(picked), 6), np.int64)
        part[:, 0], part[:, 1], part[:, 2] = s, picked, style
        part[:, 3] = rng.integers(0, 2 ** 31, len(picked))
        part[:, 5] = chars[np.arange(len(picked)), style]
        parts.append(part)
    specs = np.concatenate(parts)
    specs = specs[rng.permutation(len(specs))]
    batches, window = [], 32 * global_batch
    for start in range(0, len(specs) - global_batch + 1, window):
        part = specs[start:start + window]
        part = part[np.argsort(part[:, 5], kind='stable')]
        count = len(part) // global_batch
        groups = part[:count * global_batch, :5].reshape(count, global_batch, 5)
        batches.append(groups[rng.permutation(count)])
    return np.concatenate(batches)


def validation_specs(sources, config):
    """Per (source, style): the first eval_pictures validation rows by id, their first description, no crop."""
    groups = {}
    for s, source in enumerate(sources):
        rows = sorted(source.validation_ids, key=source.validation_ids.get)
        for style in np.flatnonzero(source.style_chars[rows].max(axis=0)) if rows else []:
            chosen = [i for i in rows if source.style_chars[i, style]][:config['eval_pictures']]
            groups[f'{source.name}/{STYLES[style]}'] = [(s, int(i), int(style), -1, 1) for i in chosen]
    return groups


# ------------------------------------------------------------------------------------------------------ describe
@torch.no_grad()
def describe(model, pixels, style, max_new=96, no_repeat=4):
    picture = model.encode(pixels)
    count = len(pixels)
    tokens = [[BOS] for _ in range(count)]
    done = [False] * count
    for _ in range(max_new):
        ids = torch.tensor(tokens, device=pixels.device)
        logits = model.decode(ids, picture, style)[:, -1].float().cpu().numpy()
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
    return [[t for t in seq[1:seq.index(EOS) if EOS in seq else None] if t not in (PAD, BOS)] for seq in tokens]


def average_precision(scores, truth):
    order = np.argsort(-scores)
    hits = truth[order]
    if hits.sum() == 0:
        return None
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


@torch.no_grad()
def measure(model, dataset, groups, device, autocast, batch=64):
    model.eval()
    report, samples = {}, []
    for name, specs in groups.items():
        total, count, scores, truths = 0.0, 0.0, [], []
        for start in range(0, len(specs), batch):
            items = dataset.__getitems__(specs[start:start + batch])
            pixels, tokens, style, labels, labelled = (t.to(device) for t in collate(items, len(model.token_position)))
            with autocast():
                _, _, per_token, keep = model(pixels, tokens, style, labels, labelled)
                if name.startswith('openimages'):
                    probability = torch.sigmoid(model.labels(model.encode(pixels)).float())
            total += float((per_token * keep).sum())
            count += float(keep.sum())
            if name.startswith('openimages'):
                keep_rows = labelled > 0
                scores.append(probability[keep_rows].cpu().numpy())
                truths.append(labels[keep_rows].cpu().numpy())
        report[name] = round(total / max(count, 1), 4)
        if scores:
            scores, truths = np.concatenate(scores), np.concatenate(truths)
            ap = [a for c in range(truths.shape[1]) if truths[:, c].sum() >= 5
                  for a in [average_precision(scores[:, c], truths[:, c])] if a is not None]
            report['openimages/label_map'] = round(float(np.mean(ap)), 4) if ap else None
        items = dataset.__getitems__(specs[:2])
        pixels, _, style, _, _ = (t.to(device) for t in collate(items))
        with autocast():
            said = describe(model, pixels, style)
        source = dataset.sources[specs[0][0]]
        for spec, ids in zip(specs[:2], said):
            samples.append({'group': name, 'id': source.validation_ids.get(spec[1]), 'said': dataset.tokenizer.decode(ids),
                            'person': source.info(spec[1])['c'][STYLES[spec[2]]][0]})
    losses = [v for k, v in report.items() if not k.endswith('label_map')]
    report['caption_loss'] = round(float(np.mean(losses)), 4)
    model.train()
    return report, samples


# ------------------------------------------------------------------------------------------------------- training
def schedule(config, step):
    if step < config['warmup']:
        return config['lr'] * (step + 1) / config['warmup']
    progress = min(1.0, (step - config['warmup']) / max(1, config['steps'] - config['warmup']))
    low = config['lr'] * config['min_lr_ratio']
    return low + (config['lr'] - low) * 0.5 * (1 + math.cos(math.pi * progress))


def write_json(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    os.replace(temp, path)


def train(args):
    distributed = 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1
    if distributed:
        dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get('LOCAL_RANK', 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            device = torch.device('cuda', local)
        else:  # a local check of the multi-process path
            device = torch.device('cpu')
    else:
        rank, world, device = 0, 1, torch.device(args.device)
    main_rank = rank == 0
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # resume: this run folder, else the newest checkpoint in an attached earlier output of this kernel
    candidates = [run / 'checkpoint.pt'] if (run / 'checkpoint.pt').exists() else [Path(p) for p in find(args.input, f'{run.name}/checkpoint.pt')]

    def saved_step(path):
        try:
            return json.loads((path.parent / 'progress.json').read_text())['step']
        except (OSError, ValueError, KeyError):
            return -1
    resume = max(candidates, key=saved_step) if candidates else None
    if main_rank and resume is not None and resume.parent != run:
        for name in os.listdir(resume.parent):  # keep earlier sessions' logs, samples and weights in this output
            if name.endswith(('.json', '.jsonl', '.safetensors')):
                shutil.copy2(resume.parent / name, run / name)
    if distributed:
        dist.barrier()

    if (run / 'config.json').exists():
        config = json.loads((run / 'config.json').read_text())
        config['steps'] = args.steps or config['steps']
    else:
        config = {**DEFAULTS, **{k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}}
        if args.source_weights:
            config['source_weights'] = {**DEFAULTS['source_weights'], **json.loads(args.source_weights)}
    classes_path = (run / 'classes.json') if (run / 'classes.json').exists() else Path(find(args.input, 'classes.json')[0])
    classes = json.loads(classes_path.read_text())
    tokenizer_path = find(args.input, 'tokenizer.json') or [str(HERE / 'tokenizer.json')]
    tokenizer = from_dict(json.loads(Path(tokenizer_path[0]).read_text()))
    if main_rank:
        write_json(run / 'config.json', config)
        if classes_path != run / 'classes.json':
            shutil.copy2(classes_path, run / 'classes.json')

    sources = load_sources(args.input, classes)
    if main_rank:
        print(json.dumps({s.name: {'train': int((s.split == 0).sum()), 'validation': int((s.split == 1).sum())} for s in sources}), flush=True)
    if not sources:
        raise SystemExit('No pictures attached: add the kani-aspectus-openimages dataset and the kani-aspectus-data output.')
    dataset = Pictures(sources, tokenizer, config, classes['labels'])
    groups = validation_specs(sources, config)

    torch.manual_seed(config['seed'])
    model = Aspectus(config, tokenizer.vocab_size, len(classes['labels']))
    prior = np.clip(np.array(classes['counts'], np.float64) / classes['pictures'], 1e-5, 0.5)
    with torch.no_grad():
        model.label_head.bias.copy_(torch.from_numpy(np.log(prior / (1 - prior)).astype(np.float32)))
    if resume is None and args.init:  # a new run that starts from an earlier run's weights (kelus/aspectus.py layout)
        found = find(args.input, args.init) if not os.path.isabs(args.init) else [args.init]
        if not found:
            raise SystemExit(f'--init {args.init}: no such file under {args.input}')
        weights = read_safetensors(found[0])
        state = {k: torch.from_numpy(v.transpose(0, 3, 1, 2).copy() if v.ndim == 4 else v.copy()) for k, v in weights.items()}
        model.load_state_dict(state, strict=True)
        if main_rank:
            print(f'started from {found[0]}', flush=True)
            write_json(run / 'init.json', {'from': found[0]})
    model.to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and 'position' not in n and not n.startswith(('token.', 'style.'))]
    rest = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and 'position' not in n and not n.startswith(('token.', 'style.')))]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': config['weight_decay']}, {'params': rest, 'weight_decay': 0.0}],
                                  lr=config['lr'], betas=(0.9, 0.98), eps=1e-8)
    half = device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] < 8
    bf16 = device.type == 'cuda' and not half
    scaler = torch.amp.GradScaler('cuda', enabled=half)

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=device.type == 'cuda')
    progress = {'step': 0, 'epoch': 0, 'position': 0, 'pictures_seen': 0, 'best': None, 'hours': 0.0, 'sessions': 0}
    if resume is not None:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if state.get('scaler') and half:
            scaler.load_state_dict(state['scaler'])
        progress = json.loads((resume.parent / 'progress.json').read_text())
        if main_rank:
            print(f"resumed from {resume} at step {progress['step']:,}", flush=True)
    progress['sessions'] = progress.get('sessions', 0) + 1
    net = (nn.parallel.DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None)
           if distributed else model)
    parameters = sum(p.numel() for p in model.parameters())
    if main_rank:
        print(f'Kani Aspectus: {parameters / 1e6:.1f}M parameters, {world} GPU(s), {"float16" if half else "bfloat16" if bf16 else "float32"}, '
              f'config {json.dumps(config)}', flush=True)

    stop = {'signal': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(signal=True))
    metrics = open(run / 'metrics.jsonl', 'a') if main_rank else None
    last_save, window = time.time(), time.time()
    sums = {'caption': 0.0, 'label': 0.0, 'norm': 0.0, 'count': 0}
    global_batch = config['batch'] * world

    def save():
        progress['hours'] = round(progress['hours'] + (time.time() - save.mark) / 3600, 3)
        save.mark = time.time()
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict() if half else None}, run / 'checkpoint.tmp.pt')
        os.replace(run / 'checkpoint.tmp.pt', run / 'checkpoint.pt')
        save_safetensors(run / 'latest.safetensors', mlx_weights(model))
        write_json(run / 'progress.json', progress)
    save.mark = time.time()

    finished = False
    while not finished and progress['step'] < config['steps']:
        batches = epoch_batches(sources, config, progress['epoch'], global_batch)
        mine = ([tuple(int(v) for v in spec) for spec in batch[rank * config['batch']:(rank + 1) * config['batch']]]
                for batch in batches[progress['position']:])
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=mine, num_workers=args.workers,
                                             collate_fn=functools.partial(collate, limit=config['max_tokens'] + 1),
                                             pin_memory=device.type == 'cuda', prefetch_factor=4 if args.workers else None)
        for pixels, tokens, style, labels, labelled in loader:
            pixels, tokens, style = pixels.to(device, non_blocking=True), tokens.to(device, non_blocking=True), style.to(device)
            labels, labelled = labels.to(device, non_blocking=True), labelled.to(device)
            lr = schedule(config, progress['step'])
            for group in optimizer.param_groups:
                group['lr'] = lr
            with autocast():
                caption, label, _, _ = net(pixels, tokens, style, labels, labelled)
                loss = caption + config['label_weight'] * label
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip'])
            scaler.step(optimizer)
            scaler.update()
            if not half and not torch.isfinite(loss):
                raise SystemExit(f'loss became {loss.item()} at step {progress["step"]}; not saving')
            progress['step'] += 1
            progress['position'] += 1
            progress['pictures_seen'] += global_batch
            sums['caption'] += caption.item()
            sums['label'] += label.item()
            sums['norm'] += float(norm) if torch.isfinite(norm) else 0.0
            sums['count'] += 1
            out_of_time = (time.time() - started) / 3600 > args.hours or stop['signal'] or (run / 'STOP').exists()
            if distributed:
                flag = torch.tensor([1.0 if out_of_time else 0.0], device=device)
                dist.all_reduce(flag)
                out_of_time = flag.item() > 0
            if main_rank and progress['step'] % 100 == 0:
                rate = sums['count'] * global_batch / (time.time() - window)
                row = {'step': progress['step'], 'epoch': progress['epoch'], 'epoch_batches': len(batches),
                       **{k: round(sums[k] / sums['count'], 4) for k in ('caption', 'label', 'norm')}, 'lr': round(lr, 7),
                       'pictures_per_second': round(rate, 1), 'scale': scaler.get_scale() if half else None,
                       'hours_left': round((config['steps'] - progress['step']) * global_batch / max(rate, 1e-9) / 3600, 2)}
                print(json.dumps(row), flush=True)
                metrics.write(json.dumps({**row, 'time': time.time()}) + '\n')
                metrics.flush()
                write_json(run / 'status.json', {**row, 'state': 'running'})
                sums, window = {'caption': 0.0, 'label': 0.0, 'norm': 0.0, 'count': 0}, time.time()
            evaluate_now = progress['step'] % config['eval_every'] == 0 or progress['step'] >= config['steps']
            if evaluate_now and main_rank:
                report, samples = measure(model, dataset, groups, device, autocast)
                better = progress['best'] is None or report['caption_loss'] < progress['best']['caption_loss']
                print(json.dumps({'step': progress['step'], 'validation': report, 'best': better, 'example': samples[0]['said'][:160]}), flush=True)
                metrics.write(json.dumps({'step': progress['step'], 'validation': report, 'time': time.time()}) + '\n')
                metrics.flush()
                with open(run / 'samples.jsonl', 'a', encoding='utf-8') as f:
                    f.write(json.dumps({'step': progress['step'], 'samples': samples}, ensure_ascii=False) + '\n')
                if better:
                    progress['best'] = {'step': progress['step'], **report}
                    save_safetensors(run / 'best.safetensors', mlx_weights(model))
            if main_rank and (evaluate_now or out_of_time or time.time() - last_save > args.save_minutes * 60):
                save()
                last_save = time.time()
            if distributed and evaluate_now:
                dist.barrier()
            if out_of_time or progress['step'] >= config['steps']:
                finished = True
                break
        else:
            progress['epoch'] += 1
            progress['position'] = 0
    if main_rank:
        if not finished or progress['step'] >= config['steps']:
            save()
        state = 'complete' if progress['step'] >= config['steps'] else 'stopped'
        write_json(run / 'status.json', {'step': progress['step'], 'state': state, 'best': progress['best'],
                                         'hours': progress['hours'], 'sessions': progress['sessions']})
        print(f"{state} at step {progress['step']:,}; best {json.dumps(progress['best'])}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    for key, value in DEFAULTS.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            p.add_argument('--' + key.replace('_', '-'), dest=key, type=type(value))
    p.add_argument('--input', default='/kaggle/input')
    p.add_argument('--folder', dest='run', default='/kaggle/working/aspectus')
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--hours', type=float, default=8.3, help='save and stop before Kaggle\'s limit')
    p.add_argument('--save-minutes', type=float, default=30)
    p.add_argument('--init', help='a new run starts from these weights (a path, or a pattern under --input such as aspectus/best.safetensors)')
    p.add_argument('--source-weights', help='JSON {source: times per epoch}, merged into the defaults')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
