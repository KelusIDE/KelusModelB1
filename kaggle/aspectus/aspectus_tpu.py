"""Kani Aspectus 2 on a Kaggle TPU v5e-8: the picture describer of kelus/aspectus.py, bigger, trained from random
weights with JAX on all 8 chips (data parallel) on every attached picture part.

The network is the one in kelus/aspectus.py and kani_aspectus.py (4 stride-2 convolutions -> picture grid -> transformer
encoder -> label head + caption decoder that looks at the grid; a style embedding at decoder position 0 says which kind
of description to write). Weights keep kelus/aspectus.py's names and MLX layouts, so best.safetensors runs with
`python -m kelus.aspectus look`.

New against the T4 trainer:
- worker processes read a whole shard at a time (Kaggle inputs are network disks, where random reads of small JPEGs
  were the bottleneck), so pictures from many shards are mixed and then grouped by description length;
- mirrored pictures, with left and right swapped in the description (not when it mentions text, which would read
  backwards, or uses "right" in another sense);
- every validation pass also writes short captions for COCO validation pictures and scores them with CIDEr-D;
- --plan-hours: the number of steps is set from the measured speed, so the learning rate ends when the planned time does.

Inputs found anywhere under --input: aspectus-data/<part>/index.jsonl + shards (build_data.py outputs), the Open Images
upload (train-index.jsonl + classes.json), tokenizer.json, and an earlier output of this kernel to continue from.
Validation rows (first ones by id per source and style) pick checkpoints; test rows are never read.

    python aspectus_tpu.py train --input /kaggle/input --folder /kaggle/working/aspectus2
    python aspectus_tpu.py train --input <dir> --folder <dir> --width 64 --heads 4 --encoder-layers 2 ...  # CPU check
"""
import argparse
from collections import Counter, defaultdict
import glob
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import struct
import sys
import threading
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # tokenizer.py sits next to this file
from tokenizer import BOS, EOS, PAD, from_dict  # noqa: E402

STORED = 160
STYLES = ['narrative', 'short', 'detailed', 'caption', 'prompt']
DEFAULTS = {
    'image_size': 160, 'width': 768, 'heads': 12, 'encoder_layers': 16, 'decoder_layers': 8, 'max_tokens': 160,
    'label_weight': 0.05, 'batch': 1024, 'lr': 7e-4, 'min_lr_ratio': 0.05, 'warmup': 4000, 'steps': 0,
    'weight_decay': 0.05, 'clip': 1.0, 'eval_every': 4000, 'eval_pictures': 512, 'cider_pictures': 512, 'seed': 2026,
    'flip': 0.5, 'chunk': 64, 'remat': 'nothing_saveable', 'styles': STYLES,
    'source_weights': {'openimages': 1.0, 'coco': 2.0, 'docci': 4.0, 'pd12m': 1.0, 'diffusiondb': 1.5, 'megalith': 1.0},
}
LENGTHS = (33, 65, 97, 129, 161)  # padded description lengths with BOS; few shapes, so few TPU compilations


def base_name(name):
    """megalith2 -> megalith: parts built by separate sessions are one source."""
    return re.sub(r'\d+$', '', name)


def find(root, pattern):
    return sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))


def write_json(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    os.replace(temp, path)


# --------------------------------------------------------------------------------------------- pictures and text
SHARD = re.compile(rb'"shard": "([^"]+)"')
TEXTY = re.compile(r'\b(text|texts|written|writing|letters?|lettering|words?|logos?|signs?|signboard|banners?|posters?|'
                   r'labels?|numbers?|numerals?|digits?|titles?|reads|reading|says|saying|inscriptions?|alphabet|font|'
                   r'clock|calendar|newspaper|book cover|license plate|number plate)\b', re.I)
OTHER_RIGHT = re.compile(r'\bright (next|in|now|there|here|angle|angled|behind|above|below|at|through|before|after|away|'
                         r'into|beside|by|under|over|up|down|out|off|across|along|outside|inside|around|on|against|'
                         r'toward|towards)\b|\ball right\b|\bright[- ]wing|\brights\b|\bupright\b', re.I)
SIDES = re.compile(r'\b(left|right)(most|wards?)?\b', re.I)


def swap_sides(text):
    def swap(m):
        word = m.group(1)
        new = {'left': 'right', 'right': 'left'}[word.lower()]
        if word.isupper():
            new = new.upper()
        elif word[0].isupper():
            new = new.capitalize()
        return new + (m.group(2) or '')
    return SIDES.sub(swap, text)


def can_mirror(text):
    return not TEXTY.search(text) and not OTHER_RIGHT.search(text)


def caption_ids(tokenizer, text, max_tokens):
    ids = tokenizer.encode(text)
    return [BOS] + (ids[:max_tokens] if len(ids) >= max_tokens else ids + [EOS])


def picture(jpeg, size, rng=None, mirror=False):
    image = Image.open(io.BytesIO(jpeg)).convert('RGB')
    if rng is not None:  # mild random crop; no colour changes (descriptions name colours)
        scale, aspect = rng.uniform(0.8, 1.0), rng.uniform(0.9, 1.1)
        w = min(image.width, int(round(image.width * math.sqrt(scale * aspect))))
        h = min(image.height, int(round(image.height * math.sqrt(scale / aspect))))
        x, y = int(rng.integers(0, image.width - w + 1)), int(rng.integers(0, image.height - h + 1))
        image = image.resize((size, size), Image.Resampling.BILINEAR, box=(x, y, x + w, y + h))
    elif image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    if mirror:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.asarray(image, dtype=np.uint8)


def scan_index(job):
    """One index file -> its shards [(shard path, first byte, end byte)] and its validation rows. build_data.py and the
    Open Images list below write a shard's rows together, so a shard is one byte range of the index."""
    path, folder = job
    shards, validation, current, start, offset = [], [], None, 0, 0
    with open(path, 'rb') as f:
        for line in f:
            match = SHARD.search(line)
            shard = match.group(1).decode() if match else None
            if shard != current:
                if current is not None:
                    shards.append((os.path.join(folder, current), start, offset))
                current, start = shard, offset
            if b'"split": "validation"' in line:
                row = json.loads(line)
                row['_path'] = os.path.join(folder, row['shard'])
                validation.append(row)
            offset += len(line)
    if current is not None:
        shards.append((os.path.join(folder, current), start, offset))
    return path, shards, validation


def openimages_index(folder, classes, work):
    """The Open Images upload (<split>.jsonl + <split>-index.jsonl) as one index in build_data.py's form, by shard."""
    column = {label: i for i, label in enumerate(classes['labels'])}
    out = Path(work) / 'openimages-index.jsonl'
    rows = []
    for split in ('train', 'validation'):
        if not (folder / f'{split}.jsonl').exists():
            continue
        listed = {}
        for line in open(folder / f'{split}.jsonl', encoding='utf-8'):
            row = json.loads(line)
            listed[row['id']] = row
        for line in open(folder / f'{split}-index.jsonl', encoding='utf-8'):
            stored = json.loads(line)
            row = listed.get(stored['id'])
            if row:
                rows.append({'id': row['id'], 'split': split, 'captions': {'narrative': row['captions']},
                             'columns': [column[label] for label in row['labels'] if label in column],
                             'labelled': bool(row['labels']), 'shard': f"{split}-{stored['shard']}",
                             'offset': stored['offset'], 'length': stored['length']})
    rows.sort(key=lambda r: (r['shard'], r['offset']))
    with open(out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return out


def scan_sources(root, classes, work):
    """Every attached picture part -> sources {name: {'shards': [...], 'validation': [...]}}."""
    jobs, names = [], {}
    for index in find(root, 'train-index.jsonl'):
        folder = Path(index).parent
        if (folder / 'classes.json').exists():
            path = openimages_index(folder, classes, work)
            jobs.append((str(path), str(folder)))
            names[str(path)] = 'openimages'
            break
    for index in find(root, 'index.jsonl'):
        folder = Path(index).parent
        if folder.parent.name == 'aspectus-data' and '/aspectus2/' not in index:
            jobs.append((index, str(folder)))
            names[index] = base_name(folder.name)
    sources = {}
    with mp.get_context('spawn').Pool(min(8, max(1, len(jobs)))) as pool:
        for path, shards, validation in pool.imap_unordered(scan_index, jobs):
            source = sources.setdefault(names[path], {'shards': [], 'validation': []})
            source['shards'] += [(shard, path, start, end) for shard, start, end in shards]
            source['validation'] += validation
    return sources


def epoch_order(table, weights, seed, epoch):
    """Shard numbers for one pass: each shard as often as its source's weight (a fraction = sometimes), shuffled."""
    rng = np.random.default_rng([seed, epoch, 7])
    order = []
    for i, (name, *_rest) in enumerate(table):
        weight = weights.get(name, 1.0)
        order += [i] * int(weight) + ([i] if rng.random() < weight % 1 else [])
    return [order[j] for j in rng.permutation(len(order))]


def worker(number, workers, table, config, tokenizer_value, epoch, out):
    """Reads whole shards (its share of each pass) and sends chunks of ready training rows."""
    tokenizer = from_dict(tokenizer_value)
    rng = np.random.default_rng([config['seed'], number, epoch, os.getpid()])
    size, max_tokens, chunk = config['image_size'], config['max_tokens'], config['chunk']
    rows_out = []
    while True:
        for i in epoch_order(table, config['source_weights'], config['seed'], epoch)[number::workers]:
            name, shard, index, start, end = table[i]
            try:
                with open(index, 'rb') as f:
                    f.seek(start)
                    lines = f.read(end - start).splitlines()
                with open(shard, 'rb') as f:
                    blob = f.read()
            except OSError as error:
                print(f'worker {number}: skipped {shard}: {error}', flush=True)
                continue
            for j in rng.permutation(len(lines)):
                row = json.loads(lines[j])
                if row['split'] != 'train':
                    continue
                styles = [s for s in row['captions'] if s in STYLES and row['captions'][s]]
                if not styles:
                    continue
                style = styles[int(rng.integers(len(styles)))]
                texts = row['captions'][style]
                text = texts[int(rng.integers(len(texts)))]
                mirror = rng.random() < config['flip'] and can_mirror(text)
                if mirror:
                    text = swap_sides(text)
                try:
                    pixels = picture(blob[row['offset']:row['offset'] + row['length']], size, rng, mirror)
                except Exception:
                    continue
                rows_out.append((pixels, caption_ids(tokenizer, text, max_tokens), STYLES.index(style),
                                 row.get('columns', []), float(bool(row.get('labelled', False)))))
                if len(rows_out) == chunk:
                    out.put((np.stack([r[0] for r in rows_out]), [r[1] for r in rows_out], [r[2] for r in rows_out],
                             [r[3] for r in rows_out], [r[4] for r in rows_out]))
                    rows_out = []
        epoch += 1


class Feed:
    """Worker processes -> global batches of similar description length, made in a background thread."""

    def __init__(self, sources, config, tokenizer_value, classes, workers, epoch):
        self.config, self.classes = config, classes
        table = [(name, shard, index, start, end) for name, source in sorted(sources.items())
                 for shard, index, start, end in source['shards']]
        context = mp.get_context('spawn')
        self.queue = context.Queue(maxsize=8 * workers)
        self.processes = [context.Process(target=worker, args=(n, workers, table, config, tokenizer_value, epoch, self.queue), daemon=True)
                          for n in range(workers)]
        for p in self.processes:
            p.start()
        self.ready = queue.Queue(maxsize=6)
        self.wait = 0.0
        threading.Thread(target=self.fill, daemon=True).start()

    def fill(self):
        batch, pool = self.config['batch'], []
        rng = np.random.default_rng(self.config['seed'])
        while True:
            while len(pool) < 16 * batch:
                pixels, tokens, styles, columns, labelled = self.queue.get()
                pool += list(zip(pixels, tokens, styles, columns, labelled))
            pool.sort(key=lambda r: len(r[1]))
            groups = [pool[k:k + batch] for k in range(0, len(pool) - batch + 1, batch)]
            pool = pool[len(groups) * batch:]
            for g in rng.permutation(len(groups)):
                self.ready.put(self.arrays(groups[g]))

    def arrays(self, rows):
        longest = max(len(r[1]) for r in rows)
        length = next((n for n in LENGTHS if n >= longest), LENGTHS[-1])
        tokens = np.full((len(rows), length), PAD, np.int32)
        labels = np.zeros((len(rows), self.classes), np.float32)
        for k, r in enumerate(rows):
            tokens[k, :len(r[1])] = r[1][:length]
            labels[k, r[3]] = 1.0
        return (np.stack([r[0] for r in rows]), tokens, np.array([r[2] for r in rows], np.int32), labels,
                np.array([r[4] for r in rows], np.float32))

    def next(self):
        began = time.time()
        item = self.ready.get()
        self.wait += time.time() - began
        return item

    def close(self):
        for p in self.processes:
            p.terminate()


# ----------------------------------------------------------------------------------------------------- weights
def initial_weights(config, vocab, classes, prior):
    """kelus/aspectus.py names and MLX layouts (convolutions [out, 3, 3, in], linear [out, in]), random from a seed."""
    rng = np.random.default_rng(config['seed'])
    d, size = config['width'], config['image_size']
    layers = config['encoder_layers'] + config['decoder_layers']
    w = {}

    def normal(shape, std=0.02):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    def linear(name, out, inp, std=0.02):
        w[name + '.weight'] = normal((out, inp), std)
        w[name + '.bias'] = np.zeros(out, np.float32)

    def norm(name, n=d):
        w[name + '.weight'] = np.ones(n, np.float32)
        w[name + '.bias'] = np.zeros(n, np.float32)
    channels = [3, d // 8, d // 4, d // 2, d]
    for i in range(4):
        fan_in = channels[i] * 9
        w[f'convolutions.{i}.weight'] = normal((channels[i + 1], 3, 3, channels[i]), math.sqrt(2.0 / fan_in))
        w[f'convolutions.{i}.bias'] = np.zeros(channels[i + 1], np.float32)
        if i < 3:
            norm(f'convolution_norms.{i}', channels[i + 1])
    w['picture_position'] = normal(((size // 16) ** 2, d))
    residual = 0.02 / math.sqrt(2 * layers)
    for kind, count in (('encoder', config['encoder_layers']), ('decoder', config['decoder_layers'])):
        for layer in range(count):
            p = f'{kind}.{layer}.'
            attentions = ['attention'] + (['look'] if kind == 'decoder' else [])
            norms = ['norm1', 'norm2'] + (['norm3'] if kind == 'decoder' else [])
            for n in norms:
                norm(p + n)
            for a in attentions:
                linear(p + a + '.query', d, d)
                linear(p + a + '.key_value', 2 * d, d)
                linear(p + a + '.out', d, d, residual)
            linear(p + 'feed_forward.up', 4 * d, d)
            linear(p + 'feed_forward.down', d, 4 * d, residual)
    norm('encoder_norm')
    norm('label_norm')
    linear('label_head', classes, d)
    w['label_head.bias'] = np.log(prior / (1 - prior)).astype(np.float32)
    w['token.weight'] = normal((vocab, d))
    w['token_position'] = normal((config['max_tokens'] + 1, d))
    w['style.weight'] = normal((len(config['styles']), d))
    norm('decoder_norm')
    return w


LAYER = re.compile(r'^(encoder|decoder)\.(\d+)\.(.+)$')


def stack(weights):
    """encoder.3.norm1.weight ... -> encoder.norm1.weight [layers, ...] (the TPU code scans over layers)."""
    out, parts = {}, defaultdict(dict)
    for name, value in weights.items():
        m = LAYER.match(name)
        if m:
            parts[f'{m.group(1)}.{m.group(3)}'][int(m.group(2))] = value
        else:
            out[name] = value
    for name, layers in parts.items():
        out[name] = np.stack([layers[i] for i in range(len(layers))])
    return out


def unstack(stacked):
    out = {}
    for name, value in stacked.items():
        kind = name.split('.', 1)[0]
        if kind in ('encoder', 'decoder') and not name.startswith(('encoder_norm', 'decoder_norm')):
            for i in range(value.shape[0]):
                out[f'{kind}.{i}.{name.split(".", 1)[1]}'] = np.asarray(value[i])
        else:
            out[name] = np.asarray(value)
    return out


def decays(name):
    """AdamW weight decay for matrices, not norms, biases, positions, token or style embeddings."""
    leaf = name.rsplit('.', 1)[-1]
    return leaf == 'weight' and 'norm' not in name and not name.startswith(('token.', 'style.'))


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


# --------------------------------------------------------------------------------------------------- the network
def build(config, mesh=None, matmul='bfloat16'):
    """Pure JAX functions: forward pieces, loss, a training step and a step of greedy description. Matrix products run
    in bfloat16 with float32 sums (matmul='float32' for exact checks against kelus/aspectus.py)."""
    import jax
    import jax.numpy as jnp
    heads, d = config['heads'], config['width']
    f32, bf16 = jnp.float32, jnp.dtype(matmul)

    def layer_norm(x, p, name):
        x = x.astype(f32)
        mean = x.mean(-1, keepdims=True)
        variance = jnp.square(x - mean).mean(-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(variance + 1e-5) * p[name + '.weight'] + p[name + '.bias']

    def linear(x, p, name):
        # bfloat16 products (summed in float32 inside the TPU) kept in bfloat16: they are what is saved for the backward
        # pass, so this halves the activation memory
        y = jnp.einsum('...i,oi->...o', x.astype(bf16), p[name + '.weight'].astype(bf16), preferred_element_type=bf16)
        return y + p[name + '.bias'].astype(bf16)

    def attention(x, source, p, name, causal):
        b, t, s = x.shape[0], x.shape[1], source.shape[1]
        q = linear(x, p, name + '.query').reshape(b, t, heads, d // heads)
        k, v = jnp.split(linear(source, p, name + '.key_value'), 2, axis=-1)
        k, v = k.reshape(b, s, heads, d // heads), v.reshape(b, s, heads, d // heads)
        o = jax.nn.dot_product_attention(q.astype(bf16), k.astype(bf16), v.astype(bf16), is_causal=causal)
        return linear(o.reshape(b, t, d), p, name + '.out')

    def feed_forward(x, p):
        return linear(jax.nn.gelu(linear(x, p, 'feed_forward.up'), approximate=False), p, 'feed_forward.down')

    def encoder_block(x, p):
        y = layer_norm(x, p, 'norm1')
        x = x + attention(y, y, p, 'attention', False)
        return x + feed_forward(layer_norm(x, p, 'norm2'), p)

    def decoder_block(x, picture, p):
        y = layer_norm(x, p, 'norm1')
        x = x + attention(y, y, p, 'attention', True)
        x = x + attention(layer_norm(x, p, 'norm2'), picture, p, 'look', False)
        return x + feed_forward(layer_norm(x, p, 'norm3'), p)

    policy = getattr(jax.checkpoint_policies, config.get("remat", "nothing_saveable"))  # memory: CPU estimate 11 GB of 16 per chip
    encoder_block_r = jax.checkpoint(encoder_block, policy=policy)
    decoder_block_r = jax.checkpoint(decoder_block, policy=policy)

    def layers(params, kind):
        prefix = kind + '.'
        return {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}

    def encode(params, pixels):
        x = pixels.astype(f32) / 127.5 - 1.0
        for i in range(4):
            x = jax.lax.conv_general_dilated(x.astype(bf16), params[f'convolutions.{i}.weight'].astype(bf16), (2, 2), ((1, 1), (1, 1)),
                                             dimension_numbers=('NHWC', 'OHWI', 'NHWC'), preferred_element_type=f32)
            x = x + params[f'convolutions.{i}.bias']
            if i < 3:
                x = jax.nn.gelu(layer_norm(x, params, f'convolution_norms.{i}'), approximate=False)
        b, h, w, c = x.shape
        x = x.reshape(b, h * w, c) + params['picture_position']
        x, _ = jax.lax.scan(lambda x, p: (encoder_block_r(x, p), None), x, layers(params, 'encoder'))
        return layer_norm(x, params, 'encoder_norm')

    def label_logits(params, picture):
        return linear(layer_norm(picture.mean(axis=1), params, 'label_norm'), params, 'label_head')

    def decode(params, tokens, picture, style):
        x = jnp.take(params['token.weight'], tokens, axis=0) + params['token_position'][:tokens.shape[1]]
        x = x.at[:, 0].add(params['style.weight'][style])
        x, _ = jax.lax.scan(lambda x, p: (decoder_block_r(x, picture, p), None), x, layers(params, 'decoder'))
        x = layer_norm(x, params, 'decoder_norm')
        return jnp.einsum('btd,vd->btv', x.astype(bf16), params['token.weight'].astype(bf16), preferred_element_type=f32)

    def token_losses(params, pixels, tokens, style):
        picture = encode(params, pixels)
        logits = decode(params, tokens[:, :-1], picture, style)
        targets = tokens[:, 1:]
        per_token = jax.nn.logsumexp(logits, axis=-1) - jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
        return per_token, (targets != PAD).astype(f32), picture

    def losses(params, pixels, tokens, style, labels, labelled):
        per_token, keep, picture = token_losses(params, pixels, tokens, style)
        caption = (per_token * keep).sum() / jnp.maximum(keep.sum(), 1.0)
        z = label_logits(params, picture)
        per_picture = (jnp.maximum(z, 0) - z * labels + jnp.log1p(jnp.exp(-jnp.abs(z)))).sum(-1)
        label = (per_picture * labelled).sum() / jnp.maximum(labelled.sum(), 1.0)
        return caption + config['label_weight'] * label, (caption, label)

    def train_step(state, pixels, tokens, style, labels, labelled, lr):
        if mesh is not None:
            spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('data'))
            pixels, tokens, style, labels, labelled = (jax.lax.with_sharding_constraint(a, spec) for a in (pixels, tokens, style, labels, labelled))
        (_, (caption, label)), grads = jax.value_and_grad(losses, has_aux=True)(state['params'], pixels, tokens, style, labels, labelled)
        norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree_util.tree_leaves(grads)))
        scale = jnp.minimum(1.0, config['clip'] / (norm + 1e-6))
        step = state['step'] + 1
        b1, b2, eps = 0.9, 0.98, 1e-8
        new = {'params': {}, 'm': {}, 'v': {}, 'step': step}
        for name, p in state['params'].items():
            g = grads[name] * scale
            m = b1 * state['m'][name] + (1 - b1) * g
            v = b2 * state['v'][name] + (1 - b2) * g * g
            update = (m / (1 - b1 ** step)) / (jnp.sqrt(v / (1 - b2 ** step)) + eps)
            if decays(name):
                update = update + config['weight_decay'] * p
            new['params'][name], new['m'][name], new['v'][name] = p - lr * update, m, v
        return new, caption, label, norm

    def eval_losses(params, pixels, tokens, style, labels):
        per_token, keep, picture = token_losses(params, pixels, tokens, style)
        return (per_token * keep).sum(-1), keep.sum(-1), jax.nn.sigmoid(label_logits(params, picture))

    def next_logits(params, picture, tokens, style, position):
        logits = decode(params, tokens, picture, style)
        return jnp.take_along_axis(logits, position[:, None, None], axis=1)[:, 0]

    return {'encode': encode, 'train_step': train_step, 'eval_losses': eval_losses, 'next_logits': next_logits,
            'losses': losses, 'decode': decode, 'label_logits': label_logits}


# ----------------------------------------------------------------------------------------------------- CIDEr-D
def cider_words(text):
    return re.sub(r'[^a-z0-9 ]+', ' ', text.lower()).split()


def cider_d(candidates, references, n=4, sigma=6.0):
    """CIDEr-D as in the COCO caption evaluation: tf-idf n-gram vectors (n = 1..4, document frequency from the
    references), clipped candidate counts, a Gaussian length penalty, times 10. candidates: [str]; references: [[str]]."""
    def grams(words):
        return [Counter(tuple(words[i:i + k]) for i in range(len(words) - k + 1)) for k in range(1, n + 1)]
    refs = [[grams(cider_words(r)) for r in rs] for rs in references]
    frequency = Counter()
    for rs in refs:
        for k in range(n):
            frequency.update(set(g for r in rs for g in r[k]))
    log_count = math.log(float(len(references)))

    def vector(counts):
        vec, norms = [], []
        for k in range(n):
            v = {g: c * (log_count - math.log(max(1.0, frequency[g]))) for g, c in counts[k].items()}
            vec.append(v)
            norms.append(math.sqrt(sum(x * x for x in v.values())))
        return vec, norms
    scores = []
    for candidate, rs, ref_text in zip(candidates, refs, references):
        words = cider_words(candidate)
        cv, cn = vector(grams(words))
        total = np.zeros(n)
        for r, text in zip(rs, ref_text):
            rv, rn = vector(r)
            delta = len(words) - len(cider_words(text))
            for k in range(n):
                dot = sum(min(value, rv[k].get(g, 0.0)) * rv[k].get(g, 0.0) for g, value in cv[k].items())
                if cn[k] and rn[k]:
                    total[k] += dot / (cn[k] * rn[k]) * math.exp(-(delta ** 2) / (2 * sigma ** 2))
        scores.append(float(total.mean() / len(rs) * 10.0))
    return float(np.mean(scores)) if scores else 0.0, scores


# ------------------------------------------------------------------------------------------------------ training
def schedule(config, step):
    if step < config['warmup']:
        return config['lr'] * (step + 1) / config['warmup']
    total = max(config['steps'], config['warmup'] + 1)
    progress = min(1.0, (step - config['warmup']) / (total - config['warmup']))
    low = config['lr'] * config['min_lr_ratio']
    return low + (config['lr'] - low) * 0.5 * (1 + math.cos(math.pi * progress))


def validation_sets(sources, config):
    """{source/style: rows}: the first rows by id per source and style, first description each; COCO 'short' rows
    with all their descriptions for CIDEr-D."""
    groups, cider = {}, []
    for name, source in sorted(sources.items()):
        rows = sorted(source['validation'], key=lambda r: r['id'])
        for style in STYLES:
            chosen = [r for r in rows if r['captions'].get(style)][:config['eval_pictures']]
            if chosen:
                groups[f'{name}/{style}'] = chosen
        if name == 'coco':
            cider = [r for r in rows if r['captions'].get('short')][:config['cider_pictures']]
    return groups, cider


PROBES = ('anime', 'selfie', 'neon', 'peacock', 'droplet', 'wave', 'aurora', 'cat', 'pizza', 'mountain', 'screenshot', 'painting')


def probe_rows(sources):
    """One validation picture per word people asked about (the first by id whose description has the word), to watch
    how descriptions of those kinds of pictures change; not scored."""
    rows = sorted((r for s in sources.values() for r in s['validation']), key=lambda r: r['id'])
    chosen = {}
    for word in PROBES:
        pattern = re.compile(rf'\b{word}s?\b', re.I)
        for r in rows:
            style = next((s for s, texts in r['captions'].items() if s in STYLES and texts and pattern.search(texts[0])), None)
            if style:
                chosen[word] = (r, style)
                break
    return chosen


def read_picture(row, size):
    """A validation picture, kept in the row after the first read (a few thousand small reads from a network disk)."""
    if '_pixels' not in row:
        with open(row['_path'], 'rb') as f:
            f.seek(row['offset'])
            row['_pixels'] = picture(f.read(row['length']), size)
    return row['_pixels']


def average_precision(scores, truth):
    order = np.argsort(-scores)
    hits = truth[order]
    if hits.sum() == 0:
        return None
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def train(args):
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # continue: this folder, else the newest checkpoint in an attached earlier output of this kernel
    def saved_step(path):
        try:
            return json.loads((Path(path).parent / 'progress.json').read_text())['step']
        except (OSError, ValueError, KeyError):
            return -1
    candidates = [run / 'checkpoint.npz'] if (run / 'checkpoint.npz').exists() else [Path(p) for p in find(args.input, f'{run.name}/checkpoint.npz')]
    resume = max(candidates, key=saved_step) if candidates else None
    if resume is not None and resume.parent != run:
        for name in os.listdir(resume.parent):  # earlier sessions' logs, samples and best weights
            if name.endswith(('.json', '.jsonl', '.safetensors')):
                shutil.copy2(resume.parent / name, run / name)
    if (run / 'config.json').exists():
        config = json.loads((run / 'config.json').read_text())
    else:
        config = {**DEFAULTS, **{k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}}
    if args.steps:
        config['steps'] = args.steps
    classes = json.loads(Path(find(args.input, 'classes.json')[0]).read_text())
    tokenizer_path = find(args.input, 'tokenizer.json') or [str(HERE / 'tokenizer.json')]
    tokenizer_value = json.loads(Path(tokenizer_path[0]).read_text())
    tokenizer = from_dict(tokenizer_value)
    write_json(run / 'config.json', config)
    shutil.copy2(Path(find(args.input, 'classes.json')[0]), run / 'classes.json')

    began = time.time()
    sources = scan_sources(args.input, classes, work)
    print(json.dumps({'sources': {n: {'shards': len(s['shards']), 'validation': len(s['validation'])} for n, s in sources.items()},
                      'scan_seconds': round(time.time() - began, 1)}), flush=True)
    if not sources:
        raise SystemExit('No pictures attached: add the picture parts (aspectus-data outputs) and the Open Images upload.')
    groups, cider_rows = validation_sets(sources, config)
    probes = probe_rows(sources)
    print(json.dumps({'validation_groups': {k: len(v) for k, v in groups.items()}, 'cider_pictures': len(cider_rows)}), flush=True)

    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    devices = jax.devices()
    mesh = Mesh(np.array(devices), ('data',))
    replicated, rows_spec = NamedSharding(mesh, PartitionSpec()), NamedSharding(mesh, PartitionSpec('data'))
    if config['batch'] % len(devices):
        raise SystemExit(f"batch {config['batch']} must divide by {len(devices)} devices")
    net = build(config, mesh)
    prior = np.clip(np.array(classes['counts'], np.float64) / classes['pictures'], 1e-5, 0.5)
    progress = {'step': 0, 'epoch': 0, 'pictures_seen': 0, 'best': None, 'best_cider': None, 'hours': 0.0, 'sessions': 0}
    if resume is not None:
        saved = np.load(resume)
        params = {k[2:]: saved[k] for k in saved.files if k.startswith('p.')}
        m = {k[2:]: saved[k] for k in saved.files if k.startswith('m.')}
        v = {k[2:]: saved[k] for k in saved.files if k.startswith('v.')}
        progress = json.loads((resume.parent / 'progress.json').read_text())
        print(f"continuing from {resume} at step {progress['step']:,}", flush=True)
    else:
        params = stack(initial_weights(config, tokenizer.vocab_size, len(classes['labels']), prior))
        m = {k: np.zeros_like(x) for k, x in params.items()}
        v = {k: np.zeros_like(x) for k, x in params.items()}
    progress['sessions'] = progress.get('sessions', 0) + 1
    state = jax.device_put({'params': params, 'm': m, 'v': v, 'step': jnp.int32(progress['step'])}, replicated)
    del params, m, v
    count = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(state['params']))
    print(f'Kani Aspectus 2: {count / 1e6:.1f}M parameters, {len(devices)} x {devices[0].device_kind}, config {json.dumps(config)}', flush=True)

    step_fn = jax.jit(net['train_step'], donate_argnums=0, out_shardings=(replicated, replicated, replicated, replicated))
    eval_fn = jax.jit(net['eval_losses'], out_shardings=(replicated, replicated, replicated))
    encode_fn = jax.jit(net['encode'], out_shardings=replicated)
    next_fn = jax.jit(net['next_logits'], out_shardings=replicated)

    def put(*arrays):
        return [jax.device_put(a, rows_spec) for a in arrays]

    def padded(n):
        return n + (-n % len(devices))

    def describe(params, pixels, style, max_new):
        """Greedy, no repeated 4-grams; one fixed-length token array, so one compilation per (batch, length)."""
        b = len(pixels)
        pixels = np.concatenate([pixels, np.zeros((padded(b) - b,) + pixels.shape[1:], np.uint8)])
        styles = np.full(len(pixels), style, np.int32)
        picture = encode_fn(params, *put(pixels))
        length = 1 + max_new
        tokens = np.full((len(pixels), length), PAD, np.int32)
        tokens[:, 0] = BOS
        done = np.zeros(len(pixels), bool)
        for t in range(max_new):
            logits = np.array(next_fn(params, picture, *put(tokens, styles, np.full(len(pixels), t, np.int32))))
            logits[:, [PAD, BOS]] = -np.inf
            for i in range(b):
                if done[i]:
                    continue
                seq = tokens[i, :t + 1].tolist()
                if len(seq) >= 4:
                    prefix = tuple(seq[-3:])
                    for j in range(len(seq) - 3):
                        if tuple(seq[j:j + 3]) == prefix:
                            logits[i, seq[j + 3]] = -np.inf
                pick = int(np.argmax(logits[i]))
                tokens[i, t + 1] = pick
                done[i] = pick == EOS
            if done[:b].all():
                break
        out = []
        for i in range(b):
            seq = tokens[i, 1:].tolist()
            seq = seq[:seq.index(EOS)] if EOS in seq else seq
            out.append(tokenizer.decode([x for x in seq if x not in (PAD, BOS)]))
        return out

    def measure(params):
        report, samples = {}, []
        e = padded(args.eval_batch)
        for name, rows in groups.items():
            style = STYLES.index(name.split('/')[1])
            total, tokens_seen, scores, truths = 0.0, 0.0, [], []
            for start in range(0, len(rows), e):
                part = rows[start:start + e]
                pixels = np.stack([read_picture(r, config["image_size"]) for r in part])
                ids = [caption_ids(tokenizer, r['captions'][name.split('/')[1]][0], config['max_tokens']) for r in part]
                length = next((n for n in LENGTHS if n >= max(map(len, ids))), LENGTHS[-1])
                tokens = np.full((e, length), PAD, np.int32)
                for k, x in enumerate(ids):
                    tokens[k, :len(x)] = x[:length]
                pixels = np.concatenate([pixels, np.zeros((e - len(part),) + pixels.shape[1:], np.uint8)])
                labels = np.zeros((e, len(classes['labels'])), np.float32)
                sums, counts, probability = eval_fn(params, *put(pixels, tokens, np.full(e, style, np.int32), labels))
                total += float(np.sum(np.array(sums)[:len(part)]))
                tokens_seen += float(np.sum(np.array(counts)[:len(part)]))
                if name.startswith('openimages/'):
                    probability = np.array(probability)
                    for k, r in enumerate(part):
                        if r.get('labelled'):
                            truth = np.zeros(len(classes['labels']), np.float32)
                            truth[r['columns']] = 1.0
                            scores.append(probability[k])
                            truths.append(truth)
            report[name] = round(total / max(tokens_seen, 1.0), 4)
            if scores:
                scores, truths = np.stack(scores), np.stack(truths)
                ap = [a for c in range(truths.shape[1]) if truths[:, c].sum() >= 5
                      for a in [average_precision(scores[:, c], truths[:, c])] if a is not None]
                report['openimages/label_map'] = round(float(np.mean(ap)), 4) if ap else None
            said = describe(params, np.stack([read_picture(r, config["image_size"]) for r in rows[:2]]), style,
                            48 if name.endswith('/short') else 110)
            for r, text in zip(rows[:2], said):
                samples.append({'group': name, 'id': r['id'], 'said': text, 'person': r['captions'][name.split('/')[1]][0]})
        losses = [v for k, v in report.items() if not k.endswith('label_map')]
        report['caption_loss'] = round(float(np.mean(losses)), 4)
        for word, (r, style) in probes.items():
            said = describe(params, read_picture(r, config['image_size'])[None], STYLES.index(style), 110)[0]
            samples.append({'group': f'probe/{word}', 'id': r['id'], 'style': style, 'said': said, 'person': r['captions'][style][0]})
        if cider_rows:
            said = []
            for start in range(0, len(cider_rows), e):
                part = cider_rows[start:start + e]
                said += describe(params, np.stack([read_picture(r, config["image_size"]) for r in part]), STYLES.index('short'), 32)
            report['coco_cider'] = round(cider_d(said, [r['captions']['short'] for r in cider_rows])[0] * 100, 1)
            samples += [{'group': 'coco/short cider', 'id': r['id'], 'said': s, 'person': r['captions']['short'][0]}
                        for r, s in zip(cider_rows[:6], said[:6])]
        return report, samples

    def save():
        progress['hours'] = round(progress['hours'] + (time.time() - save.mark) / 3600, 3)
        save.mark = time.time()
        host = jax.device_get(state)
        temp = run / 'checkpoint.tmp.npz'
        with open(temp, 'wb') as f:
            np.savez(f, **{f'p.{k}': x for k, x in host['params'].items()}, **{f'm.{k}': x for k, x in host['m'].items()},
                     **{f'v.{k}': x for k, x in host['v'].items()})
        os.replace(temp, run / 'checkpoint.npz')
        write_json(run / 'progress.json', progress)
    save.mark = time.time()

    feed = Feed(sources, config, tokenizer_value, len(classes['labels']), args.workers or max(2, min(32, (os.cpu_count() or 8) - 4)),
                progress['epoch'] * 1000 + progress['sessions'])
    stop = {'signal': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(signal=True))
    metrics = open(run / 'metrics.jsonl', 'a')
    sums, window, last_save, planned_at = {'caption': 0.0, 'label': 0.0, 'norm': 0.0, 'count': 0}, time.time(), time.time(), None
    feed.wait = 0.0
    while True:
        pixels, tokens, style, labels, labelled = feed.next()
        if config['steps'] == 0 and progress['step'] == 300 and args.plan_hours:  # set the length from the speed
            planned_at = time.time()
        if config['steps'] == 0 and planned_at and progress['step'] == 800:
            rate = 500 / (time.time() - planned_at)
            config['steps'] = int(rate * 0.95 * (args.plan_hours * 3600 - (time.time() - started)))  # 5% for validation
            write_json(run / 'config.json', config)
            print(json.dumps({'planned_steps': config['steps'], 'steps_per_second': round(rate, 3)}), flush=True)
        lr = schedule(config, progress['step']) if config['steps'] else config['lr'] * (progress['step'] + 1) / config['warmup']
        state, caption, label, norm = step_fn(state, *put(pixels, tokens, style, labels, labelled), jnp.float32(lr))
        progress['step'] += 1
        progress['pictures_seen'] += len(pixels)
        if progress['step'] % 20 == 0:  # reading values waits for the TPU; not every step
            sums['caption'] += float(caption)
            sums['label'] += float(label)
            sums['norm'] += float(norm)
            sums['count'] += 1
        out_of_time = (time.time() - started) / 3600 > args.hours or stop['signal'] or (run / 'STOP').exists()
        if progress['step'] % 100 == 0 and sums['count']:
            elapsed = time.time() - window
            row = {'step': progress['step'], **{k: round(sums[k] / sums['count'], 4) for k in ('caption', 'label', 'norm')},
                   'lr': round(lr, 7), 'pictures_per_second': round(100 * config['batch'] / elapsed, 1),
                   'waiting_for_pictures': round(feed.wait / elapsed, 3), 'steps': config['steps'],
                   'hours': round((time.time() - started) / 3600, 2)}
            print(json.dumps(row), flush=True)
            metrics.write(json.dumps({**row, 'time': time.time()}) + '\n')
            metrics.flush()
            write_json(run / 'status.json', {**row, 'state': 'running'})
            sums, window, feed.wait = {'caption': 0.0, 'label': 0.0, 'norm': 0.0, 'count': 0}, time.time(), 0.0
        finished = bool(config['steps']) and progress['step'] >= config['steps']
        if progress['step'] % config['eval_every'] == 0 or finished or (out_of_time and progress['step'] > 1000):
            began = time.time()
            report, samples = measure(state['params'])
            better = progress['best'] is None or report['caption_loss'] < progress['best']['caption_loss']
            better_cider = 'coco_cider' in report and (progress.get('best_cider') is None or report['coco_cider'] > progress['best_cider']['coco_cider'])
            print(json.dumps({'step': progress['step'], 'validation': report, 'best': better, 'seconds': round(time.time() - began, 1),
                              'example': samples[0]['said'][:160] if samples else ''}), flush=True)
            metrics.write(json.dumps({'step': progress['step'], 'validation': report, 'time': time.time()}) + '\n')
            metrics.flush()
            with open(run / 'samples.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': progress['step'], 'samples': samples}, ensure_ascii=False) + '\n')
            if better or better_cider:
                weights = unstack(jax.device_get(state['params']))
                if better:
                    progress['best'] = {'step': progress['step'], **report}
                    save_safetensors(run / 'best.safetensors', weights)
                if better_cider:
                    progress['best_cider'] = {'step': progress['step'], **report}
                    save_safetensors(run / 'best-cider.safetensors', weights)
            window += time.time() - began
        if out_of_time or finished or time.time() - last_save > args.save_minutes * 60:
            save()
            last_save = time.time()
        if out_of_time or finished:
            break
    feed.close()
    state_name = 'complete' if config['steps'] and progress['step'] >= config['steps'] else 'stopped'
    write_json(run / 'status.json', {'step': progress['step'], 'state': state_name, 'best': progress['best'],
                                     'best_cider': progress.get('best_cider'), 'hours': progress['hours'], 'sessions': progress['sessions']})
    print(f"{state_name} at step {progress['step']:,}; best {json.dumps(progress['best'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    for key, value in DEFAULTS.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            p.add_argument('--' + key.replace('_', '-'), dest=key, type=type(value))
    p.add_argument('--input', default='/kaggle/input')
    p.add_argument('--folder', dest='run', default='/kaggle/working/aspectus2')
    p.add_argument('--work', default='/tmp/aspectus2', help='scratch space for the combined Open Images index')
    p.add_argument('--workers', type=int, default=0, help='picture worker processes (0 = CPUs - 4, at most 32)')
    p.add_argument('--hours', type=float, default=8.4, help='save and stop before Kaggle\'s 9 hour TPU limit')
    p.add_argument('--plan-hours', type=float, default=16.5, help='training hours the step count is planned for')
    p.add_argument('--save-minutes', type=float, default=30)
    p.add_argument('--eval-batch', type=int, default=256)
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
