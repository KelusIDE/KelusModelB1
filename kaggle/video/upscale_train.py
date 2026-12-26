"""Kani Video Bora Upscale: a 64 -> 256 video diffusion upscaler for Kani Video Bora, trained from random weights.

The base Bora model draws 16 frames at 64x64. This model redraws the same 16 frames at 256x256. An EDM U-Net sees the
noisy 256px clip beside the 64px clip (bicubic-enlarged): 2D convolutions inside each frame, 1D convolutions and
attention across frames, so added detail is shared between frames instead of flickering. It learns from Bora's own
256px clips, box-shrunk to 64px (within about 2/255 of the ffmpeg area scaler that made the base model's data), so
the detail it draws comes from real video rather than from still photos (the Pixels upscalers paint brush-stroke
texture onto Bora frames).

Noise of a known level is added to the 64px input while training (and a fixed level at use). That teaches the model to
read the base model's fine speckle as noise, not as detail to sharpen.

Held-out: the base model's split is a fixed hash of each stock asset (data.split_for). This model trains only on
'train' assets, scores on 'validation' assets, and never loads 'test' assets.

Trains on random 8-frame, 128x128 crops; it is fully convolutional in space and in time, so it runs on 16 x 256 x 256.

    python upscale_train.py --out /kaggle/working/upscale --hours 7
    python upscale_train.py --fake --out /tmp/upscale --minutes 1 --tiny    # synthetic clips, CPU smoke test
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Run test_upscale.py first (about 4 minutes on a CPU), then --fake --tiny --minutes 1 on the GPU. Both catch
#   mistakes before the data download.
# - Train an upscaler on the same kind of pictures it will see. A still-photo upscaler turned our video frames into
#   brush strokes; this one learns from real video and removed that look.
# - The noise added to the low-resolution input (AUG_MAX while training, AUG_USE at use) teaches the model to read the
#   base model's speckle as noise. Without it, the upscaler sharpens the speckle.
# - If CUDA runs out of memory, the trainer halves the batch until a step fits. Keep activation checkpointing on for
#   large crops.
# - Watch rss_gib and available_gib in the log. A slow climb means a host-memory leak; --min-free-gib saves and stops
#   cleanly before the machine kills the run.
# - Kaggle cannot attach the output of a version that ended in ERROR. To resume one, download its checkpoint.pt and
#   upload it as a private dataset.
# - Judge with full-size results (detail and flicker against real clips and bicubic), not only the loss. A lower PSNR
#   than bicubic is normal for an upscaler that adds detail.

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import CATEGORY, CLUSTERS, LICENSES, decode, fetch, source_key, split_for, visual_stats  # noqa: E402

SIGMA_DATA, P_MEAN, P_STD = 0.5, -1.2, 1.2
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0
FRAMES, SIZE, FACTOR = 16, 256, 4
AUG_MAX, AUG_USE = 0.3, 0.1  # noise added to the 64px input, in picture units ([-1, 1])
FULL = dict(channels=64, mults=[1, 2, 3, 4], blocks=2, attention_levels=[2, 3])
TINY = dict(channels=32, mults=[1, 2], blocks=1, attention_levels=[1])


# ------------------------------------------------------------------------------------------------------------ data
def pick_rows(rows, per_cluster, split, seed='bora-upscale-2026'):
    """Up to per_cluster clips per cluster from one hash split; at most two clips per stock asset."""
    if split not in ('train', 'validation'):
        raise ValueError('The upscaler never loads test assets')
    groups, seen = defaultdict(list), set()
    for row in rows:
        path = row['std_path']
        if path in seen:
            continue
        seen.add(path)
        if row['source'] not in LICENSES or row['license'] != LICENSES[row['source']] or row['category'] not in CATEGORY:
            continue
        if not path.startswith('clips_256/shard_') or not path.endswith('.mp4') or '..' in PurePosixPath(path).parts:
            continue
        if (int(row['std_frames']), int(row['std_width']), int(row['std_height']), float(row['std_fps'])) != (37, 256, 256, 8.):
            continue
        key = source_key(row)
        if split_for(key) != split:
            continue
        groups[CATEGORY[row['category']]].append(dict(row, cluster=CATEGORY[row['category']], source_key=key, split=split))
    chosen = []
    for cluster in CLUSTERS:
        candidates = sorted(groups[cluster], key=lambda r: r['std_path'])
        random.Random(seed + ':' + cluster + ':' + split).shuffle(candidates)
        counts, picked = Counter(), 0
        for row in candidates:
            if counts[row['source_key']] >= 2:
                continue
            counts[row['source_key']] += 1
            chosen.append(row)
            picked += 1
            if picked == per_cluster:
                break
    return chosen


def window_start(row):
    room = 37 - FRAMES
    if row['split'] != 'train':
        return room // 2
    return int(hashlib.sha256(row['std_path'].encode()).hexdigest()[:8], 16) % (room + 1)


def load_clips(rows, threads=8, path=None):
    """Fetch and decode the 256px clips into one uint8 array [n, 16, 256, 256, 3]; screened like the base data.

    With path, the array is a file on local disk (np.memmap). Its pages live in the reclaimable file cache instead of
    process memory: the first full run held ~9 GB of clips in RAM and was killed by the machine after 4.5 hours."""
    def one(row):
        try:
            data = fetch(row['std_path'])
            with tempfile.NamedTemporaryFile(suffix='.mp4') as temp:
                temp.write(data)
                temp.flush()
                pixels = decode(temp.name, size=SIZE, frames=37)
        except Exception as error:  # a bad clip is skipped and counted, never fatal
            return None, type(error).__name__
        start = window_start(row)
        clip = np.ascontiguousarray(pixels[start:start + FRAMES])
        stats = visual_stats(clip)
        if stats['pixel_std'] < 2 or stats['max_jump'] > 0.40:
            return None, 'screened'
        return clip, None

    shape = (len(rows), FRAMES, SIZE, SIZE, 3)
    clips = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=shape) if path else np.empty(shape, np.uint8)
    kept, rejected = [], Counter()
    with ThreadPoolExecutor(threads) as pool:
        for begin in range(0, len(rows), 4 * threads):  # bounded chunks: finished clips never pile up in memory
            chunk = rows[begin:begin + 4 * threads]
            for row, (clip, why) in zip(chunk, pool.map(one, chunk)):
                if clip is None:
                    rejected[why] += 1
                    continue
                clips[len(kept)] = clip
                kept.append(row)
    if path:
        clips.flush()
    return clips[:len(kept)], kept, dict(rejected)


def fake_clips(count, seed):
    """Moving smooth patterns with fine texture; stands in for Bora clips in smoke tests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
    out = np.empty((count, FRAMES, SIZE, SIZE, 3), np.uint8)
    for i in range(count):
        f = rng.uniform(2, 9, 3)
        v = rng.uniform(-.03, .03, 2)
        for t in range(FRAMES):
            y, x = yy + v[0] * t, xx + v[1] * t
            base = np.stack([np.sin(2 * np.pi * (f[c] * x + f[(c + 1) % 3] * y) + c) for c in range(3)], -1)
            fine = 0.3 * np.sin(2 * np.pi * 40 * (x + y))[..., None]
            out[i, t] = ((base * 0.6 + fine) * 100 + 128).clip(0, 255).astype(np.uint8)
    return out


def random_batch(clips, n, frames, crop, rng):
    """Random clip, frame window, 4-aligned crop and mirror; returns [n, frames, 3, crop, crop] in [-1, 1]."""
    out = np.empty((n, frames, crop, crop, 3), np.uint8)
    for i in range(n):
        j = rng.integers(len(clips))
        t = rng.integers(FRAMES - frames + 1)
        y, x = (rng.integers((SIZE - crop) // FACTOR + 1, size=2) * FACTOR).tolist()
        clip = clips[j, t:t + frames, y:y + crop, x:x + crop]
        out[i] = clip[:, :, ::-1] if rng.random() < .5 else clip
    return torch.from_numpy(out).permute(0, 1, 4, 2, 3).float() / 127.5 - 1


def centre(clips, frames, crop):
    t, y = (FRAMES - frames) // 2, (SIZE - crop) // 2 // FACTOR * FACTOR
    return torch.from_numpy(np.ascontiguousarray(clips[:, t:t + frames, y:y + crop, y:y + crop])).permute(0, 1, 4, 2, 3).float() / 127.5 - 1


# -------------------------------------------------------------------------------------------------------- network
def fourier(x, freqs):
    f = x[:, None] * freqs[None] * 2 * math.pi
    return torch.cat([f.cos(), f.sin()], 1)


def norm(c):
    return nn.GroupNorm(min(32, c // 4), c)


class ResBlock(nn.Module):
    """Per-frame 2D residual block with noise-level scale/shift."""

    def __init__(self, cin, cout, emb):
        super().__init__()
        self.norm1, self.conv1 = norm(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * cout)
        self.norm2, self.conv2 = norm(cout), nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(e)[:, :, None, None].chunk(2, 1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return (self.skip(x) + h) * math.sqrt(0.5)


class TimeConv(nn.Module):
    """Residual 1D convolution across frames at every pixel (edge frames repeated); starts as the identity."""

    def __init__(self, c):
        super().__init__()
        self.norm = norm(c)
        self.conv = nn.Conv3d(c, c, (3, 1, 1), padding=(1, 0, 0), padding_mode='replicate')
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x, frames):
        bt, c, h, w = x.shape
        y = F.silu(self.norm(x)).reshape(bt // frames, frames, c, h, w).transpose(1, 2)
        return x + self.conv(y).transpose(1, 2).reshape(bt, c, h, w)


class TimeAttention(nn.Module):
    """Attention along time only, at each pixel, so it works at any picture size; starts as the identity."""

    def __init__(self, c):
        super().__init__()
        self.heads = max(1, c // 64)
        self.norm, self.qkv, self.out = norm(c), nn.Linear(c, 3 * c), nn.Linear(c, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, frames):
        bt, c, h, w = x.shape
        b = bt // frames
        y = self.norm(x).reshape(b, frames, c, h * w).permute(0, 3, 1, 2).reshape(b * h * w, frames, c)
        q, k, v = self.qkv(y).reshape(b * h * w, frames, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b * h * w, frames, c)
        y = self.out(y).reshape(b, h * w, frames, c).permute(0, 2, 3, 1).reshape(bt, c, h, w)
        return x + y


class VideoSR(nn.Module):
    """EDM U-Net on [c_in * noisy 256px clip, enlarged 64px clip]; input and output [batch, frames, 3, H, W]."""

    def __init__(self, channels=64, mults=(1, 2, 3, 4), blocks=2, attention_levels=(2, 3)):
        super().__init__()
        self.config = dict(channels=channels, mults=list(mults), blocks=blocks, attention_levels=list(attention_levels))
        emb = channels * 4
        g = torch.Generator().manual_seed(2026)
        self.register_buffer('freqs', torch.randn(64, generator=g) * 16, persistent=True)
        self.register_buffer('aug_freqs', torch.randn(32, generator=g) * 16, persistent=True)
        self.noise = nn.Sequential(nn.Linear(128 + 64, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(6, channels, 3, padding=1)

        def unit(cin, cout, level):
            return nn.ModuleList([ResBlock(cin, cout, emb), TimeConv(cout)] + ([TimeAttention(cout)] if level in attention_levels else []))

        self.down, self.up, skips, ch = nn.ModuleList(), nn.ModuleList(), [channels], channels
        for level, mult in enumerate(mults):
            for _ in range(blocks):
                self.down.append(unit(ch, channels * mult, level))
                ch = channels * mult
                skips.append(ch)
            if level < len(mults) - 1:
                self.down.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                skips.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, emb), TimeConv(ch), TimeAttention(ch), ResBlock(ch, ch, emb), TimeConv(ch)])
        for level, mult in reversed(list(enumerate(mults))):
            for _ in range(blocks + 1):
                self.up.append(unit(ch + skips.pop(), channels * mult, level))
                ch = channels * mult
            if level > 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ch, ch, 3, padding=1)))
        self.out_norm, self.out = norm(ch), nn.Conv2d(ch, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.multiple = 2 ** (len(mults) - 1)
        self.checkpointing = False  # recompute each unit in the backward pass (training memory / ~1.3x time)

    def call(self, fn, *args):
        if self.checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    @staticmethod
    def run_layers(layers, h, e, frames):
        for layer in layers:
            h = layer(h, e) if isinstance(layer, ResBlock) else layer(h, frames) if isinstance(layer, (TimeConv, TimeAttention)) else layer(h)
        return h

    def forward(self, x, c_noise, up, aug):
        b, frames, _, height, width = x.shape
        if height % self.multiple or width % self.multiple:
            raise ValueError(f'Picture size must be a multiple of {self.multiple}')
        e = F.silu(self.noise(torch.cat([fourier(c_noise, self.freqs), fourier(aug, self.aug_freqs)], 1)))
        e = e.repeat_interleave(frames, 0)
        h = self.inp(torch.cat([x, up], 2).flatten(0, 1))
        hs = [h]
        for layer in self.down:
            if isinstance(layer, nn.ModuleList):
                h = self.call(lambda h, e, layer=layer: self.run_layers(layer, h, e, frames), h, e)
            else:
                h = layer(h)
            hs.append(h)
        h = self.call(lambda h, e: self.run_layers(self.mid, h, e, frames), h, e)
        for layer in self.up:
            if isinstance(layer, nn.ModuleList):
                h = self.call(lambda h, skip, e, layer=layer: self.run_layers(layer, torch.cat([h, skip], 1), e, frames), h, hs.pop(), e)
            else:
                h = layer(h)
        return self.out(F.silu(self.out_norm(h))).reshape(b, frames, 3, height, width)


def denoise(net, x, sigma, up, aug):
    s = sigma.float().reshape(-1, 1, 1, 1, 1)
    c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
    c_out = s * SIGMA_DATA / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    c_in = 1 / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    return c_skip * x + c_out * net(c_in * x, sigma.float().log() / 4, up, aug).float()


def shrink(hr):
    """Shrink by 4 with a box average. ffmpeg's area scaler (base data) works in YUV 4:2:0, so it differs by ~2/255 on average."""
    b, t, c, h, w = hr.shape
    return F.avg_pool2d(hr.flatten(0, 1), FACTOR).reshape(b, t, c, h // FACTOR, w // FACTOR)


def condition(low, aug, noise=None):
    """Add aug-level noise at 64px (where the base model's speckle lives), then bicubic-enlarge by 4."""
    noise = torch.randn_like(low) if noise is None else noise
    noisy = low + aug.reshape(-1, 1, 1, 1, 1) * noise
    b, t, c, h, w = low.shape
    return F.interpolate(noisy.flatten(0, 1), scale_factor=FACTOR, mode='bicubic', align_corners=False).reshape(b, t, c, h * FACTOR, w * FACTOR)


def loss_fn(net, hr, generator=None, sigma=None, aug=None):
    b, device = len(hr), hr.device

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device='cpu').to(device) if generator is not None else torch.randn(*shape, device=device)

    aug = torch.rand(b, generator=generator).to(device) * AUG_MAX if aug is None else aug
    up = condition(shrink(hr), aug, randn(b, hr.shape[1], 3, hr.shape[3] // FACTOR, hr.shape[4] // FACTOR))
    sigma = (randn(b) * P_STD + P_MEAN).exp() if sigma is None else sigma
    weight = ((sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2).reshape(-1, 1, 1, 1, 1)
    prediction = denoise(net, hr + randn(*hr.shape) * sigma.reshape(-1, 1, 1, 1, 1), sigma, up, aug)
    return (weight * (prediction - hr) ** 2).mean()


@torch.no_grad()
def upscale(net, low, steps=20, aug=AUG_USE, seed=0, autocast=False):
    """EDM Heun sampler. low: [batch, frames, 3, h, w] in [-1, 1]; returns [batch, frames, 3, 4h, 4w] in [-1, 1]."""
    g = torch.Generator().manual_seed(seed)
    device = low.device
    augs = torch.full((len(low),), float(aug), device=device)
    up = condition(low, augs, torch.randn(low.shape, generator=g).to(device))
    t = torch.linspace(0, 1, steps, dtype=torch.float64)
    times = ((SIGMA_MAX ** (1 / RHO) + t * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO).tolist() + [0.]
    x = torch.randn(up.shape, generator=g).to(device) * times[0]
    kind = 'cuda' if device.type == 'cuda' else 'mps' if device.type == 'mps' else 'cpu'

    def d(value, sigma):
        with torch.autocast(kind, dtype=torch.float16, enabled=autocast):
            return denoise(net, value, torch.full((len(value),), sigma, device=device), up, augs)

    for t0, t1 in zip(times, times[1:]):
        slope = (x - d(x, t0)) / t0
        proposal = x + (t1 - t0) * slope
        x = x + (t1 - t0) * (slope + (proposal - d(proposal, t1)) / t1) / 2 if t1 > 0 else proposal
        if not torch.isfinite(x).all():
            raise RuntimeError('Nonfinite upscaled video')
    return x.clamp(-1, 1)


# ----------------------------------------------------------------------------------------------------- evaluation
SIGMAS = [0.02, 0.1, 0.3, 0.7, 1.5, 4.0]


@torch.no_grad()
def validation_loss(net, clips, device, batch=4):
    """Fixed sigmas, augs and noise on centre crops of the validation clips: comparable between runs."""
    net.eval()
    data, total, count = centre(clips, 8, 128), 0., 0
    g = torch.Generator().manual_seed(811)
    for sigma in SIGMAS:
        for i in range(0, len(data), batch):
            hr = data[i:i + batch].to(device)
            s = torch.full((len(hr),), sigma, device=device)
            aug = torch.full((len(hr),), AUG_USE, device=device)
            total += loss_fn(net, hr, generator=g, sigma=s, aug=aug).item() * len(hr)
            count += len(hr)
    return total / max(1, count)


def psnr(a, b):
    return float(10 * torch.log10(4 / ((a - b) ** 2).mean().clamp(min=1e-10)))


def detail(x):
    """Mean absolute Laplacian of the grey picture (in [-1, 1] units): how much fine detail a clip has."""
    g = x.mean(-3)
    return float((4 * g[..., 1:-1, 1:-1] - g[..., :-2, 1:-1] - g[..., 2:, 1:-1] - g[..., 1:-1, :-2] - g[..., 1:-1, 2:]).abs().mean())


def host_memory():
    """(this process's resident GiB, machine's available GiB) from /proc on Linux; (None, None) elsewhere."""
    try:
        rss = int(next(l for l in open('/proc/self/status') if l.startswith('VmRSS:')).split()[1]) / 2 ** 20
        available = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable:')).split()[1]) / 2 ** 20
        return round(rss, 2), round(available, 2)
    except (OSError, StopIteration):
        return None, None


def trim_host_memory():
    """Hand freed heap pages back to the OS (glibc only). Upscaler v2's resident memory grew ~2.25 GiB per 1,000 steps
    with no list holding batches, which looks like heap fragmentation from DataParallel's per-step threads."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


def flicker(x):
    return float((x[:, 1:] - x[:, :-1]).abs().mean())


@torch.no_grad()
def full_size_scores(net, clips, device, steps, autocast, out=None, count=12):
    """Upscale whole 16 x 64 x 64 validation clips; PSNR, detail and flicker against the real 256px clips and bicubic."""
    net.eval()
    rows, sheets = [], []
    for n, i in enumerate(np.linspace(0, len(clips) - 1, min(count, len(clips))).round().astype(int).tolist()):
        hr = torch.from_numpy(np.ascontiguousarray(clips[i:i + 1])).permute(0, 1, 4, 2, 3).float().to(device) / 127.5 - 1
        low = shrink(hr)
        bicubic = condition(low, torch.zeros(1, device=device), torch.zeros_like(low)).clamp(-1, 1)
        sr = upscale(net, low, steps=steps, seed=i, autocast=autocast)
        rows.append(dict(psnr_sr=psnr(sr, hr), psnr_bicubic=psnr(bicubic, hr), detail_sr=detail(sr), detail_bicubic=detail(bicubic),
                         detail_real=detail(hr), flicker_sr=flicker(sr), flicker_bicubic=flicker(bicubic), flicker_real=flicker(hr)))
        if out is not None and n < 4:
            pick = [0, 5, 10, 15]
            strip = [F.interpolate(low[0, pick], scale_factor=FACTOR, mode='nearest'), bicubic[0, pick], sr[0, pick], hr[0, pick]]
            sheets.append(torch.cat([torch.cat(list(s), 2) for s in strip], 1))
    summary = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    if out is not None and sheets:
        from PIL import Image
        picture = ((torch.cat(sheets, 1).permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(picture).save(out)
    return summary


def save_video(clip, path, fps=8, loops=3):
    """clip: [frames, 3, H, W] in [-1, 1] -> H.264 MP4."""
    frames = ((clip.permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    t, h, w, _ = frames.shape
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{w}x{h}',
                    '-framerate', str(fps), '-i', 'pipe:0', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(path)],
                   input=frames.tobytes() * loops, check=True, timeout=120)


# -------------------------------------------------------------------------------------------------------- training
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hours', type=float, default=7.)
    p.add_argument('--minutes', type=float, default=0., help='overrides --hours (smoke tests)')
    p.add_argument('--train-per-cluster', type=int, default=200)
    p.add_argument('--val-per-cluster', type=int, default=4)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--crop', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--save-minutes', type=float, default=30.)
    p.add_argument('--sample-steps', type=int, default=20)
    p.add_argument('--resume', type=Path)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--fake', action='store_true', help='synthetic clips, no download')
    p.add_argument('--tiny', action='store_true', help='small network for smoke tests')
    p.add_argument('--no-checkpointing', action='store_true', help='keep all activations (faster, far more GPU memory)')
    p.add_argument('--min-free-gib', type=float, default=2., help='save and finish if machine RAM available drops below this')
    p.add_argument('--clip-dir', default=tempfile.gettempdir(), help='local disk folder for the training clip file (not saved output)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args(argv)
    started = time.monotonic()
    budget = a.minutes * 60 if a.minutes else a.hours * 3600
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    def say(**fields):
        line = json.dumps(dict(fields, minutes=round((time.monotonic() - started) / 60, 1)))
        print(line, flush=True)
        with open(a.out / 'log.jsonl', 'a') as f:
            f.write(line + '\n')

    if a.fake:
        train, val = fake_clips(a.train_per_cluster, 1), fake_clips(a.val_per_cluster, 2)
        data_info = dict(fake=True, train=len(train), validation=len(val))
    else:
        from grow_data import manifest_rows
        rows = manifest_rows()
        train_rows, val_rows = pick_rows(rows, a.train_per_cluster, 'train'), pick_rows(rows, a.val_per_cluster, 'validation')
        assert not {r['source_key'] for r in train_rows} & {r['source_key'] for r in val_rows}
        val, val_rows, val_rejected = load_clips(val_rows, a.threads)
        disk = Path(a.clip_dir)
        disk.mkdir(parents=True, exist_ok=True)
        need = len(train_rows) * FRAMES * SIZE * SIZE * 3
        on_disk = shutil.disk_usage(disk).free > need + 4 * 2 ** 30
        train, train_rows, train_rejected = load_clips(train_rows, a.threads, disk / 'bora-upscale-train.npy' if on_disk else None)
        say(phase='clips', storage='disk' if on_disk else 'memory', gib=round(need / 2 ** 30, 2))
        data_info = dict(manifest_rows=len(rows), train=len(train), validation=len(val), train_rejected=train_rejected,
                         validation_rejected=val_rejected, train_sources=len({r['source_key'] for r in train_rows}),
                         split='data.split_for(source_key): train assets only; validation assets for scores; test assets never loaded')
        with open(a.out / 'credits.jsonl', 'w') as f:
            for r in train_rows + val_rows:
                f.write(json.dumps({k: r[k] for k in ('std_path', 'split', 'cluster', 'source', 'license', 'original_url')}) + '\n')
    say(phase='data', **data_info)

    config = dict(format='kani-video-upscale-v1', factor=FACTOR, frames=FRAMES, size=SIZE, aug_max=AUG_MAX, aug_use=AUG_USE,
                  **(TINY if a.tiny else FULL), external_pretrained_weights=False,
                  initialization='random: all weights trained by Kani', data=data_info)
    net = VideoSR(**{k: config[k] for k in ('channels', 'mults', 'blocks', 'attention_levels')}).to(device)
    net.checkpointing = not a.no_checkpointing
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    config['parameters'] = sum(x.numel() for x in net.parameters())
    optimizer = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    step, best = 0, float('inf')
    if a.resume:
        saved = torch.load(a.resume, map_location='cpu', weights_only=False)
        if {k: saved['config'][k] for k in ('channels', 'mults', 'blocks', 'attention_levels')} != net.config:
            raise ValueError('Checkpoint network shape differs')
        net.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        step, best = saved['step'], saved['best']
    gpus = torch.cuda.device_count() if device.type == 'cuda' else 1
    model = nn.DataParallel(net) if gpus > 1 else net
    def probe(batch):
        hr = random_batch(train, batch, a.frames, a.crop, rng).to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            value = loss_fn(model, hr)
        scaler.scale(value).backward()
        optimizer.zero_grad(set_to_none=True)

    while device.type == 'cuda':  # one trial step; halve the batch until it fits
        torch.cuda.reset_peak_memory_stats()
        try:
            probe(a.batch)
            break
        except torch.OutOfMemoryError:
            pass
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if a.batch // 2 < gpus:
            raise RuntimeError('Even the smallest batch does not fit in GPU memory')
        a.batch //= 2
        say(phase='memory', batch=a.batch)
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device.type == 'cuda' else None
    config.update(batch=a.batch, frames_per_clip=a.frames, crop=a.crop, checkpointing=net.checkpointing)
    (a.out / 'config.json').write_text(json.dumps(config, indent=1))
    say(phase='model', parameters=config['parameters'], gpus=gpus, start_step=step, autocast=amp, batch=a.batch,
        checkpointing=net.checkpointing, peak_gib=peak)

    def checkpoint():
        torch.save(dict(model=net.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        step=step, best=best, config=config), a.out / 'checkpoint.tmp')
        (a.out / 'checkpoint.tmp').replace(a.out / 'checkpoint.pt')

    def save_best():
        from safetensors.torch import save_file
        save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(a.out / 'best.tmp'))
        (a.out / 'best.tmp').replace(a.out / 'best.safetensors')

    if not a.resume:
        best = validation_loss(ema, val, device)
        save_best()
        say(phase='validation', step=step, loss=round(best, 5), best=round(best, 5))
    saved_at, window, losses, skipped = time.monotonic(), time.monotonic(), [], 0
    final_reserve = 900 if not a.minutes else 0
    net.train()
    while time.monotonic() - started < budget - final_reserve:
        for group in optimizer.param_groups:
            group['lr'] = a.lr * min(1., (step + 1) / a.warmup)
        hr = random_batch(train, a.batch, a.frames, a.crop, rng).to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            loss = loss_fn(model, hr)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if torch.isfinite(grad):
            scaler.step(optimizer)
        else:
            skipped += 1
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        decay = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            for target, source in zip(ema.parameters(), net.parameters()):
                target.lerp_(source, 1 - decay)
        step += 1
        losses.append(loss.item())
        if step % 100 == 0:
            trim_host_memory()
            rss, available = host_memory()
            say(phase='train', step=step, loss=round(float(np.mean(losses)), 5), grad=round(float(grad), 3), skipped=skipped,
                steps_per_second=round(100 / (time.monotonic() - window), 2), rss_gib=rss, available_gib=available)
            losses, window = [], time.monotonic()
            if available is not None and available < a.min_free_gib:
                # The first full run was killed (SIGKILL) at step ~8,100 with no warning; stop cleanly instead.
                say(phase='low-memory', step=step, available_gib=available)
                break
        if step % a.eval_every == 0:
            score = validation_loss(ema, val, device)
            net.train()
            if score < best:
                best = score
                save_best()
            say(phase='validation', step=step, loss=round(score, 5), best=round(best, 5))
        if time.monotonic() - saved_at > a.save_minutes * 60:
            checkpoint()
            saved_at = time.monotonic()
    score = validation_loss(ema, val, device)
    if score < best:
        best = score
        save_best()
    checkpoint()
    say(phase='validation', step=step, loss=round(score, 5), best=round(best, 5))

    from safetensors.torch import load_file
    final = VideoSR(**net.config).to(device)
    final.load_state_dict(load_file(str(a.out / 'best.safetensors'), device=str(device)))
    final.eval()
    scores = full_size_scores(final, val, device, a.sample_steps, amp, out=a.out / 'validation-sheet.png',
                              count=2 if a.minutes else 12)
    for i in range(min(2, len(val))):
        hr = torch.from_numpy(np.ascontiguousarray(val[i:i + 1])).permute(0, 1, 4, 2, 3).float().to(device) / 127.5 - 1
        sr = upscale(final, shrink(hr), steps=a.sample_steps, seed=i, autocast=amp)
        save_video(sr[0], a.out / f'validation-{i}-upscaled.mp4')
        save_video(hr[0], a.out / f'validation-{i}-real.mp4')
    result = dict(steps=step, best_validation_loss=round(best, 5), skipped_steps=skipped, full_size=scores,
                  hours=round((time.monotonic() - started) / 3600, 2))
    (a.out / 'results.json').write_text(json.dumps(result, indent=1))
    say(phase='done', **result)
    return result


if __name__ == '__main__':
    main()
