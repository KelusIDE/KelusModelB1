"""Kani Pixels Broad v4 on a Kaggle TPU v5e-8: caption -> 64x64 picture, with our own Kani Otter 4.13 reading the caption.

v1-v3 (kaggle/pixels_broad/train.py, one T4) taught a small caption encoder from nothing next to the picture model, on
80k COCO pictures in batches of 32. The captions never mattered: after 6,000 steps the right caption lowered the held-out
loss by 0.07% (0.2% at high noise) and every prompt drew the same scene. v4 changes three things:

- the caption is read by the first `text_layers` blocks of Kani Otter 4.13 (306M, trained from scratch by Kelus Corp.),
  frozen; the U-Net only learns to look at what Otter already understands (cross-attention after each attention
  block, plus the mean of the caption's states added to the noise-level embedding);
- the pictures are the captioned photo parts built for Kani Aspectus (COCO, Megalith, PD12M, DOCCI, Open Images
  narratives: millions of pictures instead of 80k). AI-made pictures (DiffusionDB) are left out. Only 'train' rows are
  read; validation rows measure; test rows are never read;
- JAX on all 8 TPU chips (data parallel), batch 256.

The U-Net is kani_pixels_v3.py's (EDM, 64x64), warm-started from the Kani Pixels v3 weights; its parameters keep the
PyTorch names and layouts (convolutions [out, in, kh, kw], linear [out, in]) so the exported .npz loads into
train.py's CaptionUNet-style modules. Otter keeps kelus/model.py's names and layouts.

    python pixels_tpu.py train --input /kaggle/input --folder /kaggle/working/pixels-broad-v4
"""
import argparse
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import signal
import sys
import threading
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # aspectus_tpu.py and tokenizer.py sit next to this file
import aspectus_tpu as at  # noqa: E402  (picture shards: scan, decode, mirror)
from tokenizer import BOS, EOS, PAD, from_dict  # noqa: E402

SIGMA_DATA, P_MEAN, P_STD = 0.5, -1.2, 1.2
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0
PROMPTS = [
    'A red bus driving down a city street.',
    'A dog running across a grassy field.',
    'A cat sitting on a wooden chair.',
    'A bowl of fruit on a kitchen table.',
    'A snowy mountain beneath a blue sky.',
    'A person riding a bicycle beside a building.',
    'A boat floating on a lake.',
    'A bird standing on a tree branch.',
]
STYLES = ['short', 'caption', 'narrative', 'detailed']  # not 'prompt' (DiffusionDB prompts for AI pictures)
LENGTHS = (32, 64)  # padded caption lengths (BOS ... EOS): two shapes, two compilations
DEFAULTS = {
    'size': 64, 'batch': 256, 'lr': 1e-4, 'text_lr_mult': 4.0, 'warmup': 1000, 'min_lr_ratio': 0.1, 'steps': 0,
    'weight_decay': 0.01, 'clip': 1.0, 'eval_every': 2000, 'eval_pictures': 256, 'seed': 2026, 'flip': 0.5,
    'chunk': 64, 'text_layers': 16, 'max_tokens': 62, 'caption_dropout': 0.15, 'guidance': 3.0, 'sample_steps': 32,
    'ema_halflife_kimg': 500.0, 'ema_rampup': 0.05,
    'source_weights': {'coco': 2.0, 'megalith': 1.0, 'pd12m': 1.0, 'docci': 1.0, 'openimages': 0.5, 'diffusiondb': 0.0},
}


def caption_ids(tokenizer, text, max_tokens):
    return [BOS] + tokenizer.encode(' '.join(text.split()))[:max_tokens] + [EOS]


def pad_ids(rows, length=None):
    longest = max(len(r) for r in rows)
    length = length or next((n for n in LENGTHS if n >= longest), LENGTHS[-1])
    out = np.full((len(rows), length), PAD, np.int32)
    for k, r in enumerate(rows):
        r = r[:length]
        out[k, :len(r)] = r
    return out


# ------------------------------------------------------------------------------------------------------ pictures
def worker(number, workers, table, config, tokenizer_value, epoch, out):
    """Reads whole shards (its share of each pass) and sends chunks of (64x64 pictures, caption ids)."""
    tokenizer = from_dict(tokenizer_value)
    rng = np.random.default_rng([config['seed'], number, epoch, os.getpid()])
    rows_out = []
    while True:
        for i in at.epoch_order(table, config['source_weights'], config['seed'], epoch)[number::workers]:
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
                styles = [s for s in STYLES if row['captions'].get(s)]
                if not styles:
                    continue
                texts = row['captions'][styles[int(rng.integers(len(styles)))]]
                text = texts[int(rng.integers(len(texts)))]
                mirror = rng.random() < config['flip'] and at.can_mirror(text)
                if mirror:
                    text = at.swap_sides(text)
                try:
                    pixels = at.picture(blob[row['offset']:row['offset'] + row['length']], config['size'], rng, mirror)
                except Exception:
                    continue
                rows_out.append((pixels, caption_ids(tokenizer, text, config['max_tokens'])))
                if len(rows_out) == config['chunk']:
                    out.put((np.stack([r[0] for r in rows_out]), [r[1] for r in rows_out]))
                    rows_out = []
        epoch += 1


class Feed:
    """Worker processes -> global batches of similar caption length; a share of captions replaced by the empty one
    (classifier-free guidance)."""

    def __init__(self, sources, config, tokenizer_value, workers, epoch):
        self.config = config
        table = [(name, shard, index, start, end) for name, source in sorted(sources.items())
                 for shard, index, start, end in source['shards'] if config['source_weights'].get(name, 1.0) > 0]
        if not table:
            raise SystemExit('No picture shards with a positive source weight')
        context = mp.get_context('spawn')
        self.queue = context.Queue(maxsize=8 * workers)
        self.processes = [context.Process(target=worker, args=(n, workers, table, config, tokenizer_value, epoch, self.queue), daemon=True)
                          for n in range(workers)]
        for p in self.processes:
            p.start()
        self.ready = queue.Queue(maxsize=6)
        self.wait = 0.0
        self.rng = np.random.default_rng([config['seed'], epoch, 11])
        threading.Thread(target=self.fill, daemon=True).start()

    def fill(self):
        batch, pool = self.config['batch'], []
        while True:
            while len(pool) < 16 * batch:
                pixels, ids = self.queue.get()
                pool += list(zip(pixels, ids))
            pool.sort(key=lambda r: len(r[1]))
            groups = [pool[k:k + batch] for k in range(0, len(pool) - batch + 1, batch)]
            pool = pool[len(groups) * batch:]
            for g in self.rng.permutation(len(groups)):
                rows = groups[g]
                ids = [[BOS, EOS] if self.rng.random() < self.config['caption_dropout'] else r[1] for r in rows]
                self.ready.put((np.stack([r[0] for r in rows]), pad_ids(ids)))

    def next(self):
        began = time.time()
        item = self.ready.get()
        self.wait += time.time() - began
        return item

    def close(self):
        for p in self.processes:
            p.terminate()


# ------------------------------------------------------------------------------------------------------ weights
def load_otter(path, layers):
    """kelus-b1 .npz -> (tokenizer dict, config, {token, stacked block weights of the first `layers` blocks})."""
    with np.load(path, allow_pickle=False) as z:
        header = json.loads(str(z['header']))
        config = header['config']
        if config.get('positions') != 'rope' or layers > config['layers']:
            raise ValueError(f'Otter checkpoint does not fit: {config}')
        names = ['norm1.gain', 'norm1.bias', 'norm2.gain', 'norm2.bias', 'q', 'k', 'v', 'projection', 'up', 'down']
        weights = {'token': z['parameter.token'].astype(np.float32)}
        for name in names:
            weights['blocks.' + name] = np.stack([z[f'parameter.block{i}.{name}'] for i in range(layers)]).astype(np.float32)
    return header['tokenizer'], config, weights


def unet_plan(config):
    """kani_pixels_v3.UNet's layers in order: (list name, index, kind, has attention)."""
    size, mults, blocks, attention = config['size'], config['mults'], config['blocks'], config['attention']
    plan, res = {'down': [], 'mid': [], 'up': []}, size
    for level, _ in enumerate(mults):
        for _ in range(blocks):
            plan['down'].append(('block', res in attention))
        if level < len(mults) - 1:
            plan['down'].append(('down', False))
            res //= 2
    plan['mid'] = [('block', True), ('block', False)]
    for level, _ in reversed(list(enumerate(mults))):
        for _ in range(blocks + 1):
            plan['up'].append(('block', res in attention))
        if level > 0:
            plan['up'].append(('up', False))
            res *= 2
    return plan


def initial_weights(parent, config, text_width, seed):
    """Kani Pixels v3 U-Net + new caption layers (text_*): cross-attention outputs start at zero, so step 0 draws what
    the parent drew. Returns (trainable, frozen)."""
    rng = np.random.default_rng(seed)
    with np.load(parent, allow_pickle=False) as z:
        weights = {k: z[k].astype(np.float32) for k in z.files}
    frozen = {'fourier.freqs': weights.pop('fourier.freqs'), 'null_label': weights.pop('label.weight')[-1]}
    emb = config['channels'] * 4
    weights['text_norm.weight'] = np.ones(text_width, np.float32)
    weights['text_norm.bias'] = np.zeros(text_width, np.float32)
    weights['text_projection.weight'] = (rng.standard_normal((emb, text_width)) * 0.02).astype(np.float32)
    weights['text_projection.bias'] = np.zeros(emb, np.float32)
    for part, layers in unet_plan(config).items():
        for i, (kind, attention) in enumerate(layers):
            if kind == 'block' and attention:
                c = weights[f'{part}.{i}.conv2.weight'].shape[0]
                name = f'text_cross.{part}{i}'
                bound = 1 / math.sqrt(c)
                weights[name + '.norm.weight'] = np.ones(c, np.float32)
                weights[name + '.norm.bias'] = np.zeros(c, np.float32)
                weights[name + '.q.weight'] = rng.uniform(-bound, bound, (c, c, 1, 1)).astype(np.float32)
                weights[name + '.q.bias'] = np.zeros(c, np.float32)
                weights[name + '.kv.weight'] = rng.uniform(-1 / math.sqrt(text_width), 1 / math.sqrt(text_width), (2 * c, text_width)).astype(np.float32)
                weights[name + '.kv.bias'] = np.zeros(2 * c, np.float32)
                weights[name + '.out.weight'] = np.zeros((c, c, 1, 1), np.float32)
                weights[name + '.out.bias'] = np.zeros(c, np.float32)
    if any(not np.isfinite(v).all() for v in weights.values()):
        raise ValueError('Parent contains nonfinite weights')
    return weights, frozen


def decays(name):
    return name.endswith('.weight') and 'norm' not in name


# ------------------------------------------------------------------------------------------------------ network
def build(config, otter_config, mesh=None, matmul='bfloat16'):
    """Pure JAX: otter (caption -> states), unet, denoise, the training step, held-out losses and the sampler."""
    import jax
    import jax.numpy as jnp
    f32, low = jnp.float32, jnp.dtype(matmul)
    plan = unet_plan(config)
    width, heads = otter_config['width'], otter_config['heads']
    head = width // heads
    half = head // 2
    angles = np.arange(LENGTHS[-1])[:, None] * 10000.0 ** (-np.arange(half) / half)
    rope_cos = np.concatenate([np.cos(angles)] * 2, axis=1).astype(np.float32)
    rope_sin = np.concatenate([np.sin(angles)] * 2, axis=1).astype(np.float32)

    # --- Otter (frozen)
    def otter_norm(x, gain, bias):
        mean = x.mean(-1, keepdims=True)
        variance = jnp.square(x - mean).mean(-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(variance + 1e-5) * gain + bias

    def otter(weights, ids):
        b, t = ids.shape
        cos, sin = rope_cos[:t, None, :], rope_sin[:t, None, :]
        causal = np.tril(np.ones((t, t), bool))

        def rotate(x):
            return x * cos + jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1) * sin

        def matmul_(x, w):
            return jnp.einsum('...i,io->...o', x.astype(low), w.astype(low), preferred_element_type=f32)

        def block(x, p):
            h = otter_norm(x, p['norm1.gain'], p['norm1.bias'])
            q, k, v = (matmul_(h, p[n]).reshape(b, t, heads, head) for n in ('q', 'k', 'v'))
            q, k = rotate(q), rotate(k)
            scores = jnp.einsum('bqhd,bkhd->bhqk', q.astype(low), k.astype(low), preferred_element_type=f32) / math.sqrt(head)
            weights_ = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf), axis=-1)
            mixed = jnp.einsum('bhqk,bkhd->bqhd', weights_.astype(low), v.astype(low), preferred_element_type=f32)
            x = x + matmul_(mixed.reshape(b, t, width), p['projection'])
            up = jax.nn.gelu(matmul_(otter_norm(x, p['norm2.gain'], p['norm2.bias']), p['up']), approximate=True)
            return x + matmul_(up, p['down'])

        x = jnp.take(weights['token'], ids, axis=0).astype(f32)
        blocks = {k[len('blocks.'):]: v for k, v in weights.items() if k.startswith('blocks.')}
        x, _ = jax.lax.scan(lambda x, p: (block(x, p), None), x, blocks)
        return jax.lax.stop_gradient(x)

    # --- U-Net pieces (NHWC inside; PyTorch layouts in the weights)
    def conv(x, p, name, stride=1):
        w = p[name + '.weight']
        pad = w.shape[-1] // 2
        # output in the input type (the TPU sums in float32 inside): a float32 output type breaks the gradient of a
        # bfloat16 convolution in some JAX versions
        y = jax.lax.conv_general_dilated(x.astype(low), w.astype(low), (stride, stride), ((pad, pad), (pad, pad)),
                                         dimension_numbers=('NHWC', 'OIHW', 'NHWC'))
        return y.astype(f32) + p[name + '.bias']

    def linear(x, p, name):
        return jnp.einsum('...i,oi->...o', x.astype(low), p[name + '.weight'].astype(low), preferred_element_type=f32) + p[name + '.bias']

    def group_norm(x, p, name, groups=32):
        b, h, w, c = x.shape
        y = x.astype(f32).reshape(b, h, w, groups, c // groups)
        mean = y.mean((1, 2, 4), keepdims=True)
        variance = jnp.square(y - mean).mean((1, 2, 4), keepdims=True)
        y = ((y - mean) * jax.lax.rsqrt(variance + 1e-5)).reshape(b, h, w, c)
        return y * p[name + '.weight'] + p[name + '.bias']

    def layer_norm(x, p, name):
        mean = x.mean(-1, keepdims=True)
        variance = jnp.square(x - mean).mean(-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(variance + 1e-5) * p[name + '.weight'] + p[name + '.bias']

    def self_attention(x, p, name):
        b, h, w, c = x.shape
        n = max(1, c // 64)
        qkv = conv(group_norm(x, p, name + '.norm'), p, name + '.qkv').reshape(b, h * w, 3, n, c // n)
        y = jax.nn.dot_product_attention(qkv[:, :, 0].astype(low), qkv[:, :, 1].astype(low), qkv[:, :, 2].astype(low))
        y = conv(y.reshape(b, h, w, c).astype(f32), p, name + '.out')
        return (x + y) * math.sqrt(0.5)

    def cross_attention(x, words, keep, p, name):
        b, h, w, c = x.shape
        n = max(1, c // 64)
        q = conv(group_norm(x, p, name + '.norm'), p, name + '.q').reshape(b, h * w, n, c // n)
        kv = linear(words, p, name + '.kv').reshape(b, words.shape[1], 2, n, c // n)
        y = jax.nn.dot_product_attention(q.astype(low), kv[:, :, 0].astype(low), kv[:, :, 1].astype(low),
                                         mask=keep[:, None, None, :])
        return x + conv(y.reshape(b, h, w, c).astype(f32), p, name + '.out')

    def res_block(x, e, p, name, attention, key, train):
        h = conv(jax.nn.silu(group_norm(x, p, name + '.norm1')), p, name + '.conv1')
        scale, shift = jnp.split(linear(e, p, name + '.emb')[:, None, None, :], 2, axis=-1)
        h = jax.nn.silu(group_norm(h, p, name + '.norm2') * (1 + scale) + shift)
        if train and config['dropout'] > 0:
            keep_ = jax.random.bernoulli(key, 1 - config['dropout'], h.shape)
            h = jnp.where(keep_, h / (1 - config['dropout']), 0.0)
        h = conv(h, p, name + '.conv2')
        skip = conv(x, p, name + '.skip') if name + '.skip.weight' in p else x
        x = (skip + h) * math.sqrt(0.5)
        return self_attention(x, p, name + '.attention') if attention else x

    def text_condition(p, states, ids):
        """Otter states -> (vector added to the noise embedding, normalized word states, which words are real)."""
        keep = ids != PAD
        words = layer_norm(states, p, 'text_norm')
        mask = keep[..., None].astype(f32)
        pooled = (words * mask).sum(1) / jnp.maximum(mask.sum(1), 1.0)
        return linear(pooled, p, 'text_projection'), words, keep

    def unet(p, frozen, x, c_noise, cond, words, keep, key=None, train=False):
        freqs = frozen['fourier.freqs']
        f = c_noise.astype(f32)[:, None] * (2 * math.pi * freqs)[None]
        f = jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=1)
        e = linear(jax.nn.silu(linear(f, p, 'noise.0')), p, 'noise.2')
        e = jax.nn.silu(e + frozen['null_label'] + cond)
        keys = iter(jax.random.split(key, 64)) if key is not None else iter([None] * 64)

        def run(part, i, h):
            name = f'{part}.{i}'
            h = res_block(h, e, p, name, plan[part][i][1], next(keys), train)
            cross = f'text_cross.{part}{i}'
            return cross_attention(h, words, keep, p, cross) if cross + '.q.weight' in p else h

        h = conv(x, p, 'inp')
        hs = [h]
        for i, (kind, _) in enumerate(plan['down']):
            h = run('down', i, h) if kind == 'block' else conv(h, p, f'down.{i}.conv', stride=2)
            hs.append(h)
        for i, _ in enumerate(plan['mid']):
            h = run('mid', i, h)
        for i, (kind, _) in enumerate(plan['up']):
            if kind == 'block':
                h = run('up', i, jnp.concatenate([h, hs.pop()], axis=-1))
            else:
                h = conv(jnp.repeat(jnp.repeat(h, 2, axis=1), 2, axis=2), p, f'up.{i}.conv')
        return conv(jax.nn.silu(group_norm(h, p, 'out_norm')), p, 'out')

    def denoise(p, frozen, x, sigma, cond, words, keep, key=None, train=False):
        s = sigma.astype(f32)[:, None, None, None]
        c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
        c_out = s * SIGMA_DATA / jnp.sqrt(s ** 2 + SIGMA_DATA ** 2)
        c_in = 1 / jnp.sqrt(s ** 2 + SIGMA_DATA ** 2)
        return c_skip * x + c_out * unet(p, frozen, c_in * x, jnp.log(sigma) / 4, cond, words, keep, key, train)

    def to_unit(pixels):
        return pixels.astype(f32) / 127.5 - 1.0

    def loss_fn(p, frozen, states, ids, x, sigma, noise, key):
        cond, words, keep = text_condition(p, states, ids)
        weight = ((sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2)[:, None, None, None]
        out = denoise(p, frozen, x + noise * sigma[:, None, None, None], sigma, cond, words, keep, key, True)
        return (weight * jnp.square(out - x)).mean()

    half_precision = low == jnp.float16  # T4: float16 needs loss scaling (bfloat16 and float32 do not)

    def train_step(state, frozen, otter_weights, pixels, ids, lr, ema_beta, key):
        """One AdamW step on the whole batch. config['accum'] > 1 splits it into that many slices (each with rows from
        every device) whose gradients are averaged, so a big batch fits a small GPU. A step whose gradients are not
        finite changes nothing; with float16 it halves the loss scale (grown again after 1000 good steps)."""
        if mesh is not None:
            spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('data'))
            pixels, ids = (jax.lax.with_sharding_constraint(a, spec) for a in (pixels, ids))
        else:
            spec = None
        x = to_unit(pixels)
        k1, k2, k3 = jax.random.split(key, 3)
        sigma = jnp.exp(jax.random.normal(k1, (x.shape[0],)) * P_STD + P_MEAN)
        noise = jax.random.normal(k2, x.shape)
        loss_scale = state['scale']

        def part_grads(x, ids, sigma, noise, key):
            if spec is not None:
                x, ids, sigma, noise = (jax.lax.with_sharding_constraint(a, spec) for a in (x, ids, sigma, noise))
            states = otter(otter_weights, ids)
            loss, grads = jax.value_and_grad(lambda p: loss_fn(p, frozen, states, ids, x, sigma, noise, key) * loss_scale)(
                state['params'])
            return loss / loss_scale, {k: g.astype(f32) / loss_scale for k, g in grads.items()}

        accum = int(config.get('accum') or 1)
        if accum == 1:
            loss, grads = part_grads(x, ids, sigma, noise, k3)
        else:
            def slices(a):  # (batch, ...) -> (accum, batch / accum, ...): slice i holds rows i, i + accum, ...
                return a.reshape((a.shape[0] // accum, accum) + a.shape[1:]).swapaxes(0, 1)

            def add(total, part):
                loss, grads = part_grads(*part)
                return (total[0] + loss, {k: total[1][k] + grads[k] for k in grads}), None
            zero = (jnp.float32(0), {k: jnp.zeros_like(v, f32) for k, v in state['params'].items()})
            (loss, grads), _ = jax.lax.scan(add, zero, (slices(x), slices(ids), slices(sigma), slices(noise),
                                                        jax.random.split(k3, accum)))
            loss, grads = loss / accum, {k: g / accum for k, g in grads.items()}
        norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree_util.tree_leaves(grads)))
        finite = jnp.isfinite(norm)
        scale = jnp.minimum(1.0, config['clip'] / (norm + 1e-6))
        step = state['step'] + finite.astype(state['step'].dtype)
        b1, b2, eps = 0.9, 0.999, 1e-8
        new = {'params': {}, 'm': {}, 'v': {}, 'ema': {}, 'step': step}
        for name, p in state['params'].items():
            rate = lr * (config['text_lr_mult'] if name.startswith('text_') else 1.0)
            g = jnp.where(finite, grads[name] * scale, 0.0)
            m = b1 * state['m'][name] + (1 - b1) * g
            v = b2 * state['v'][name] + (1 - b2) * g * g
            if decays(name):
                p = p * (1 - rate * config['weight_decay'])
            p = p - rate * (m / (1 - b1 ** step)) / (jnp.sqrt(v / (1 - b2 ** step)) + eps)
            keep = lambda new_value, old: jnp.where(finite, new_value, old)  # noqa: E731
            new['params'][name] = keep(p, state['params'][name])
            new['m'][name], new['v'][name] = keep(m, state['m'][name]), keep(v, state['v'][name])
            new['ema'][name] = keep(state['ema'][name] * ema_beta + p * (1 - ema_beta), state['ema'][name])
        if half_precision:
            good = jnp.where(finite, state['good'] + 1, 0)
            new['scale'] = jnp.where(finite, jnp.where(good >= 1000, loss_scale * 2, loss_scale), loss_scale / 2)
            new['good'] = jnp.where(good >= 1000, 0, good)
        else:
            new['scale'], new['good'] = loss_scale, state['good']
        return new, loss, norm

    def held_out(p, frozen, otter_weights, pixels, ids, wrong_ids, sigma, noise):
        """Per-picture weighted losses with the picture's own caption and with another picture's."""
        x = to_unit(pixels)
        noisy = x + noise * sigma[:, None, None, None]
        weight = ((sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2)[:, None, None, None]
        out = []
        for c in (ids, wrong_ids):
            cond, words, keep = text_condition(p, otter(otter_weights, c), c)
            out.append((weight * jnp.square(denoise(p, frozen, noisy, sigma, cond, words, keep) - x)).mean((1, 2, 3)))
        return out[0], out[1]

    def sample(p, frozen, otter_weights, ids, null_ids, noise, guidance):
        """EDM Heun sampler (config['sample_steps'] steps) with classifier-free guidance; returns [-1, 1] pictures."""
        steps = config['sample_steps']
        t = np.linspace(0, 1, steps)
        times = (SIGMA_MAX ** (1 / RHO) + t * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
        times = jnp.asarray(np.append(times, 0.0), f32)
        both = jnp.concatenate([ids, null_ids])
        cond, words, keep = text_condition(p, otter(otter_weights, both), both)
        b = ids.shape[0]

        def guided(x, sigma):
            out = denoise(p, frozen, jnp.concatenate([x, x]), jnp.full((2 * b,), sigma), cond, words, keep)
            a, n = out[:b], out[b:]
            return n + guidance * (a - n)

        def step(i, x):
            t0, t1 = times[i], times[i + 1]
            d = (x - guided(x, t0)) / t0
            proposal = x + (t1 - t0) * d
            heun = x + (t1 - t0) * (d + (proposal - guided(proposal, jnp.maximum(t1, 1e-8))) / jnp.maximum(t1, 1e-8)) / 2
            return jnp.where(t1 > 0, heun, proposal)

        x = noise * times[0]
        return jnp.clip(jax.lax.fori_loop(0, steps, step, x), -1, 1)

    return {'otter': otter, 'unet': unet, 'denoise': denoise, 'text_condition': text_condition,
            'train_step': train_step, 'held_out': held_out, 'sample': sample, 'loss_fn': loss_fn}


# --------------------------------------------------------------------------------------------------------- run
def schedule(config, step):
    """Warmup then cosine decay; a later phase (phase_start/phase_lr, see --phase-lr) runs its own warmup and decay
    from where the earlier plan ended."""
    start = config.get('phase_start') or 0
    peak = config['phase_lr'] if start else config['lr']
    step -= start
    if step < config['warmup']:
        return peak * (step + 1) / config['warmup']
    if not config['steps']:
        return peak
    total = max(config['steps'] - start, config['warmup'] + 1)
    progress = min(1.0, (step - config['warmup']) / (total - config['warmup']))
    low = peak * config['min_lr_ratio']
    return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * progress))


def ema_beta(config, batch, seen):
    halflife = config['ema_halflife_kimg'] * 1000
    if config['ema_rampup']:
        halflife = min(halflife, seen * config['ema_rampup'])
    return 0.5 ** (batch / max(halflife, 1e-8))


def held_out_rows(sources, count):
    """First validation rows by id with a usable caption: COCO, then Megalith (the photo part most like the prompts)."""
    chosen = {}
    for name in ('coco', 'megalith', 'pd12m'):
        rows = sorted((r for r in sources.get(name, {}).get('validation', []) if any(r['captions'].get(s) for s in STYLES)),
                      key=lambda r: r['id'])[:count]
        if len(rows) >= 16:
            chosen[name] = rows
    return chosen


def find(root, pattern):
    return sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))


def write_json(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, indent=1))
    os.replace(temp, path)


def save_grid(pictures, path, columns=8, scale=2):
    pictures = ((np.asarray(pictures) + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    rows = [np.concatenate(pictures[k:k + columns], axis=1) for k in range(0, len(pictures), columns)]
    grid = np.concatenate(rows, axis=0)
    Image.fromarray(grid).resize((grid.shape[1] * scale, grid.shape[0] * scale), Image.Resampling.NEAREST).save(path)


def train(args):
    started = time.time()
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    def saved_step(path):
        try:
            return json.loads((Path(path).parent / 'progress.json').read_text())['step']
        except (OSError, ValueError, KeyError):
            return -1
    candidates = [run / 'checkpoint.npz'] if (run / 'checkpoint.npz').exists() else [Path(p) for p in find(args.input, f'{run.name}/checkpoint.npz')]
    resume = max(candidates, key=saved_step) if candidates else None
    if resume is not None and resume.parent != run:
        for name in os.listdir(resume.parent):  # earlier sessions' logs, samples and settings
            if name.endswith(('.json', '.jsonl', '.png')):
                shutil.copy2(resume.parent / name, run / name)
    if (run / 'config.json').exists():
        config = json.loads((run / 'config.json').read_text())
    else:
        config = {**DEFAULTS, **{k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}}
    planned_end = config['steps'] or float('inf')  # the step count the saved plan ends at (before --steps)
    if args.steps:
        config['steps'] = args.steps

    otter_path = Path(args.otter or (find(args.input, 'kani-otter-4-13.npz') or [''])[0])
    parent_path = Path(args.parent or (find(args.input, 'kani-pixels-v3.npz') or [''])[0])
    if not otter_path.is_file() or not parent_path.is_file():
        raise SystemExit('Attach the weights: kani-otter-4-13.npz and kani-pixels-v3.npz (+ .json)')
    tokenizer_value, otter_config, otter_weights = load_otter(otter_path, config['text_layers'])
    tokenizer = from_dict(tokenizer_value)
    parent_config = json.loads(parent_path.with_suffix('.json').read_text())
    for key in ('size', 'channels', 'mults', 'blocks', 'attention', 'dropout'):
        config.setdefault(key, parent_config[key])
    if config['size'] != parent_config['size']:
        raise SystemExit('Picture size differs from the parent U-Net')
    config.update(model='Kani Pixels Broad v4', text_encoder='Kani Otter 4.13 (frozen, first text_layers blocks)',
                  text_width=otter_config['width'])
    if 'otter_sha256' not in config:
        digest = hashlib.sha256()
        with open(otter_path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                digest.update(chunk)
        config['otter_sha256'] = digest.hexdigest()
    write_json(run / 'config.json', config)
    write_json(run / 'prompts.json', PROMPTS)
    (run / 'tokenizer.json').write_text(json.dumps(tokenizer_value))

    began = time.time()
    classes = find(args.input, 'classes.json')
    classes = json.loads(Path(classes[0]).read_text()) if classes else {'labels': []}
    sources = at.scan_sources(args.input, classes, work)
    sources = {k: v for k, v in sources.items() if config['source_weights'].get(k, 1.0) > 0}
    print(json.dumps({'sources': {n: {'shards': len(s['shards']), 'validation': len(s['validation'])} for n, s in sources.items()},
                      'scan_seconds': round(time.time() - began, 1)}), flush=True)
    if not sources:
        raise SystemExit('No pictures attached: add the Aspectus picture parts')
    checks = held_out_rows(sources, config['eval_pictures'])
    if not checks:
        raise SystemExit('No validation rows to measure captions with')

    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    devices = jax.devices()
    if args.require_tpu and devices[0].platform != 'tpu':
        raise SystemExit(f'No TPU (found {devices[0].platform}); not training here')
    mesh = Mesh(np.array(devices), ('data',))
    replicated, rows_spec = NamedSharding(mesh, PartitionSpec()), NamedSharding(mesh, PartitionSpec('data'))
    if config['batch'] % len(devices):
        raise SystemExit(f"batch {config['batch']} must divide by {len(devices)} devices")
    net = build(config, otter_config, mesh, args.matmul)
    progress = {'step': 0, 'pictures_seen': 0, 'hours': 0.0, 'sessions': 0, 'epoch': 0}
    params, frozen = initial_weights(parent_path, config, otter_config['width'], config['seed'])
    if resume is not None:
        saved = np.load(resume)
        params = {k[2:]: saved[k] for k in saved.files if k.startswith('p.')}
        m = {k[2:]: saved[k] for k in saved.files if k.startswith('m.')}
        v = {k[2:]: saved[k] for k in saved.files if k.startswith('v.')}
        ema = {k[2:]: saved[k] for k in saved.files if k.startswith('e.')}
        progress = json.loads((resume.parent / 'progress.json').read_text())
        print(f"continuing from {resume} at step {progress['step']:,}", flush=True)
        if args.phase_lr and progress['step'] >= planned_end:  # the earlier plan is done: a new warmup + decay
            config.update(phase_start=progress['step'], phase_lr=args.phase_lr,
                          steps=args.steps if args.steps and args.steps > progress['step'] else 0)
            write_json(run / 'config.json', config)
            print(json.dumps({'new_phase_at': progress['step'], 'phase_lr': args.phase_lr}), flush=True)
    else:
        m = {k: np.zeros_like(x) for k, x in params.items()}
        v = {k: np.zeros_like(x) for k, x in params.items()}
        ema = {k: x.copy() for k, x in params.items()}
    progress['sessions'] = progress.get('sessions', 0) + 1
    progress['session_start_step'] = progress['step']
    config['accum'] = args.accum  # how the batch is split for this machine; not part of the plan
    start_scale = 2.0 ** 15 if args.matmul == 'float16' else 1.0
    state = jax.device_put({'params': params, 'm': m, 'v': v, 'ema': ema, 'step': jnp.int32(progress['step']),
                            'scale': jnp.float32(start_scale), 'good': jnp.int32(0)}, replicated)
    frozen = jax.device_put(frozen, replicated)
    otter_dev = jax.device_put({k: (x if k == 'token' else x.astype(jnp.bfloat16)) for k, x in otter_weights.items()}, replicated)
    del params, m, v, ema, otter_weights
    count = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(state['params']))
    print(f"Kani Pixels Broad v4: {count / 1e6:.1f}M trainable parameters + Otter 4.13 x {config['text_layers']} blocks (frozen), "
          f"{len(devices)} x {devices[0].device_kind}, config {json.dumps(config)}", flush=True)

    step_fn = jax.jit(net['train_step'], donate_argnums=0, out_shardings=(replicated, replicated, replicated))
    held_fn = jax.jit(net['held_out'], out_shardings=(replicated, replicated))
    sample_fn = jax.jit(net['sample'], out_shardings=replicated)

    def put(*arrays):
        return [jax.device_put(a, rows_spec) for a in arrays]

    e = args.eval_batch + (-args.eval_batch % len(devices))

    def measure(params):
        """Matched vs other-picture caption losses on validation rows, at the usual noise levels and at sigma 2.5,
        with the same noise every time."""
        report = {}
        for name, rows in checks.items():
            rng = np.random.default_rng(123)
            texts = [r['captions'][next(s for s in STYLES if r['captions'].get(s))][0] for r in rows]
            ids = [caption_ids(tokenizer, t, config['max_tokens']) for t in texts]
            sums = {'loss': 0.0, 'shuffled': 0.0, 'high': 0.0, 'high_shuffled': 0.0}
            for start in range(0, len(rows), e):
                part = list(range(start, min(start + e, len(rows))))
                pixels = np.stack([at.read_picture(rows[k], config['size']) for k in part])
                pad = e - len(part)
                pixels = np.concatenate([pixels, np.zeros((pad,) + pixels.shape[1:], np.uint8)])
                right = pad_ids([ids[k] for k in part] + [[BOS, EOS]] * pad, LENGTHS[-1])
                wrong = pad_ids([ids[(k + 17) % len(rows)] for k in part] + [[BOS, EOS]] * pad, LENGTHS[-1])
                noise = rng.standard_normal(pixels.shape).astype(np.float32)
                sigma = np.exp(rng.standard_normal(e) * P_STD + P_MEAN).astype(np.float32)
                for key, s in (('', sigma), ('high', np.full(e, 2.5, np.float32))):
                    a, b = held_fn(params, frozen, otter_dev, *put(pixels, right, wrong, s, noise))
                    a, b = np.array(a)[:len(part)], np.array(b)[:len(part)]
                    sums['high' if key else 'loss'] += float(a.sum())
                    sums['high_shuffled' if key else 'shuffled'] += float(b.sum())
            n = len(rows)
            loss, shuffled, high, high_shuffled = (sums[k] / n for k in ('loss', 'shuffled', 'high', 'high_shuffled'))
            report[name] = {'loss': round(loss, 5), 'shuffled_caption_loss': round(shuffled, 5),
                            'caption_gap': round((shuffled - loss) / shuffled, 5),
                            'high_noise_loss': round(high, 5), 'high_noise_shuffled_loss': round(high_shuffled, 5),
                            'high_noise_gap': round((high_shuffled - high) / high_shuffled, 5), 'pictures': n}
        names = list(report)
        report['caption_gap'] = round(float(np.mean([report[k]['caption_gap'] for k in names])), 5)
        report['high_noise_gap'] = round(float(np.mean([report[k]['high_noise_gap'] for k in names])), 5)
        report['loss'] = round(float(np.mean([report[k]['loss'] for k in names])), 5)
        return report

    def draw(params, path):
        """The 8 prompts twice: one starting noise per row, the same across a row, so only the caption differs."""
        rng = np.random.default_rng(7)
        size = config['size']
        noise = np.concatenate([np.repeat(rng.standard_normal((1, size, size, 3)), len(PROMPTS), 0) for _ in range(2)]).astype(np.float32)
        ids = pad_ids([caption_ids(tokenizer, p, config['max_tokens']) for p in PROMPTS] * 2, LENGTHS[-1])
        null = pad_ids([[BOS, EOS]] * len(ids), LENGTHS[-1])
        pictures = np.array(sample_fn(params, frozen, otter_dev, *put(ids, null, noise), jnp.float32(config['guidance'])))
        if not np.isfinite(pictures).all():
            raise RuntimeError('Nonfinite sample')
        save_grid(pictures, path)

    def save():
        progress['hours'] = round(progress['hours'] + (time.time() - save.mark) / 3600, 3)
        save.mark = time.time()
        host = jax.device_get(state)
        temp = run / 'checkpoint.tmp.npz'
        with open(temp, 'wb') as f:
            np.savez(f, **{f'{p}.{k}': x for p, part in (('p', 'params'), ('m', 'm'), ('v', 'v'), ('e', 'ema'))
                           for k, x in host[part].items()})
        os.replace(temp, run / 'checkpoint.npz')
        write_json(run / 'progress.json', progress)
    save.mark = time.time()

    if progress['step'] == 0:
        baseline = measure(state['ema'])
        write_json(run / 'baseline.json', baseline)
        print(json.dumps({'phase': 'baseline', **baseline}), flush=True)
        draw(state['ema'], run / 'samples-000000.png')
    workers = args.workers or max(2, min(48, (os.cpu_count() or 8) - 4))
    feed = Feed(sources, config, tokenizer_value, workers, progress['epoch'] * 1000 + progress['sessions'])
    stop = {'signal': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(signal=True))
    metrics = open(run / 'metrics.jsonl', 'a')
    sums, window, last_save, planned_at = {'loss': 0.0, 'norm': 0.0, 'count': 0}, time.time(), time.time(), None
    key = jax.random.PRNGKey(config['seed'])
    report = None
    try:
        while True:
            pixels, ids = feed.next()
            if not config['steps'] and progress['step'] - progress['session_start_step'] == 300 and args.plan_hours:
                planned_at = time.time()
            if not config['steps'] and planned_at and progress['step'] - progress['session_start_step'] == 800:
                rate = 500 / (time.time() - planned_at)
                config['steps'] = progress['step'] + int(rate * 0.92 * (args.plan_hours * 3600 - (time.time() - started)))
                write_json(run / 'config.json', config)
                print(json.dumps({'planned_steps': config['steps'], 'steps_per_second': round(rate, 3)}), flush=True)
            lr = schedule(config, progress['step'])
            beta = ema_beta(config, len(pixels), progress['pictures_seen'] + len(pixels))
            state, loss, norm = step_fn(state, frozen, otter_dev, *put(pixels, ids), jnp.float32(lr), jnp.float32(beta),
                                        jax.random.fold_in(key, progress['step']))
            progress['step'] += 1
            progress['pictures_seen'] += len(pixels)
            if progress['step'] % 20 == 0:  # reading values waits for the TPU; not every step
                sums['loss'] += float(loss)
                sums['norm'] += float(norm)
                sums['count'] += 1
                if not math.isfinite(sums['loss']):
                    raise RuntimeError(f"Nonfinite training loss at step {progress['step']}")
            out_of_time = (time.time() - started) / 3600 > args.hours or stop['signal'] or (run / 'STOP').exists()
            if progress['step'] % 100 == 0 and sums['count']:
                elapsed = time.time() - window
                row = {'step': progress['step'], 'loss': round(sums['loss'] / sums['count'], 5),
                       'norm': round(sums['norm'] / sums['count'], 4), 'lr': round(lr, 8),
                       'pictures_per_second': round(100 * config['batch'] / elapsed, 1),
                       'waiting_for_pictures': round(feed.wait / elapsed, 3), 'steps': config['steps'],
                       'pictures_seen': progress['pictures_seen'], 'hours': round((time.time() - started) / 3600, 2)}
                print(json.dumps(row), flush=True)
                metrics.write(json.dumps({**row, 'time': time.time()}) + '\n')
                metrics.flush()
                write_json(run / 'status.json', {**row, 'state': 'running', 'released': False})
                sums, window, feed.wait = {'loss': 0.0, 'norm': 0.0, 'count': 0}, time.time(), 0.0
            finished = bool(config['steps']) and progress['step'] >= config['steps']
            if progress['step'] % config['eval_every'] == 0 or finished or out_of_time:
                began = time.time()
                report = measure(state['ema'])
                draw(state['ema'], run / f"samples-{progress['step']:06d}.png")
                print(json.dumps({'step': progress['step'], 'validation': report, 'seconds': round(time.time() - began, 1)}), flush=True)
                metrics.write(json.dumps({'step': progress['step'], 'validation': report, 'time': time.time()}) + '\n')
                metrics.flush()
                window += time.time() - began
            if out_of_time or finished or time.time() - last_save > args.save_minutes * 60:
                save()
                last_save = time.time()
            if out_of_time or finished:
                break
    except Exception as error:
        write_json(run / 'status.json', {'state': 'failed', 'step': progress['step'], 'released': False, 'error': str(error)})
        raise
    finally:
        feed.close()
    ema = jax.device_get(state['ema'])
    export = {k: np.asarray(x, np.float32) for k, x in ema.items()}
    export['fourier.freqs'] = np.asarray(jax.device_get(frozen['fourier.freqs']))
    export['label.weight'] = np.asarray(jax.device_get(frozen['null_label']))[None]
    temp = run / 'kani-pixels-broad-v4.tmp.npz'
    with open(temp, 'wb') as f:
        np.savez_compressed(f, **export)
    os.replace(temp, run / 'kani-pixels-broad-v4.npz')
    complete = bool(config['steps']) and progress['step'] >= config['steps']
    state_out = {'state': 'complete' if complete else 'session_finished', 'step': progress['step'], 'steps': config['steps'],
                 'pictures_seen': progress['pictures_seen'], 'hours': progress['hours'], 'sessions': progress['sessions'],
                 'validation': report, 'released': False,
                 'captions_matter': bool(report and (report['caption_gap'] >= .01 or report['high_noise_gap'] >= .05)),
                 'review': 'Look at the sample grids before anything ships; denoising loss alone does not prove picture quality.'}
    write_json(run / 'status.json', state_out)
    print(json.dumps(state_out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    for key, value in DEFAULTS.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            p.add_argument('--' + key.replace('_', '-'), dest=key, type=type(value))
    p.add_argument('--input', default='/kaggle/input')
    p.add_argument('--folder', dest='run', default='/kaggle/working/pixels-broad-v4')
    p.add_argument('--work', default='/tmp/pixels-broad-v4')
    p.add_argument('--otter', help='kelus-b1 .npz of Kani Otter 4.13 (default: found under --input)')
    p.add_argument('--parent', help='Kani Pixels v3 .npz (default: found under --input)')
    p.add_argument('--workers', type=int, default=0, help='picture worker processes (0 = CPUs - 4, at most 48)')
    p.add_argument('--hours', type=float, default=8.3, help="save and stop before Kaggle's 9 hour TPU limit")
    p.add_argument('--plan-hours', type=float, default=8.3, help='training hours the step count (and learning rate decay) is planned for')
    p.add_argument('--phase-lr', type=float, default=0.0,
                   help='continuing a finished run: start a new warmup + cosine phase peaking at this learning rate')
    p.add_argument('--save-minutes', type=float, default=30)
    p.add_argument('--eval-batch', type=int, default=64)
    p.add_argument('--matmul', default='bfloat16', help="'float32' for exact CPU checks, 'float16' for T4 GPUs")
    p.add_argument('--accum', type=int, default=1, help='split each batch into this many slices (small GPUs)')
    p.add_argument('--require-tpu', type=int, default=1)
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
