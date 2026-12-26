"""Kani Pixels upscalers, trained from random weights (PyTorch, one GPU each):

  sr1  64 -> 256 diffusion upscaler (EDM). A U-Net sees the noisy 256-pixel picture beside the low-resolution picture
       (bicubic-enlarged, with a little noise added whose level it is told), and draws the missing detail. No text.
  sr2  x4 fast upscaler (256 -> 1024 in use). A residual convolution network on top of a bicubic enlargement, trained
       with L1 + a frequency loss on full-size photo patches whose low-resolution copy is blurred, resized, noised and
       JPEG-compressed at random so it copes with sr1's output. An optional late phase adds a small patch discriminator.

Both are fully convolutional apart from sr1's attention at 1/8 size, so they run on 16:9 pictures too.
Data: COCO 2017 full-size photos (train2017 for training, val2017 held out for samples and scores).

    python train_sr.py sr1 --images /kaggle/input --out /kaggle/working/sr1 --device cuda:0 --hours 10.3
    python train_sr.py sr2 --images /kaggle/input --out /kaggle/working/sr2 --device cuda:1 --hours 10.3
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Train one part per GPU (sr1 on cuda:0, sr2 on cuda:1) so both finish in one session.
# - Degrade the low-resolution training input the way real inputs are degraded (blur, noise, JPEG). sr2 learns to
#   clean up sr1's output because of this.
# - A photo upscaler paints its own photo texture onto other kinds of pictures. For video or drawings, train on that
#   kind of data instead (see kaggle/video/upscale_train.py).
# - Keep the GAN phase (--gan-after-hours) small and late. It adds crispness but can add fake texture; compare samples
#   before and after.
# - If you export to the browser, test the export early. WebGPU had a bug with 6-channel convolutions that only showed
#   up there.

import argparse
import glob
import io
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMA_DATA, P_MEAN, P_STD = 0.5, -1.2, 1.2
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0
AUG_TRAIN_MAX, AUG_USE = 0.25, 0.08  # noise added to sr1's low-resolution input (picture units, [-1, 1])


# --------------------------------------------------------------------------------------------------------- data
def find_images(root, split):
    """COCO 2017 photo paths of one split ('train2017' or 'val2017')."""
    found = sorted(glob.glob(os.path.join(root, '**', split, '*.jpg'), recursive=True))
    if not found:
        raise SystemExit(f'No {split} pictures under {root}: attach awsaf49/coco-2017-dataset')
    return found


def to_tensor(picture):
    return torch.from_numpy(np.asarray(picture, np.float32) / 127.5 - 1.0).permute(2, 0, 1)


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def degrade(hr, scale, rng):
    """Low-resolution copy of a PIL picture for sr2: random blur, resize kind, noise and JPEG."""
    w, h = hr.size
    x = hr
    if rng.random() < 0.7:
        x = x.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.5)))
    x = x.resize((w // scale, h // scale), rng.choice([Image.BICUBIC, Image.BILINEAR, Image.BOX, Image.LANCZOS]))
    if rng.random() < 0.5:
        array = np.asarray(x, np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0, 4), (h // scale, w // scale, 3))
        x = Image.fromarray(array.clip(0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        buffer = io.BytesIO()
        x.save(buffer, 'JPEG', quality=rng.randint(70, 95))
        buffer.seek(0)
        x = Image.open(buffer).convert('RGB')
    return x


class Pairs(torch.utils.data.IterableDataset):
    """Endless (low, high) pairs. sr1: 256 crops of a photo shrunk so its short side is 256-384, low = 64 box-resized.
    sr2: `size` crops at 50-100% of full size, low = degrade(high) at 1/4."""

    def __init__(self, paths, part, size, seed):
        self.paths, self.part, self.size, self.seed = paths, part, size, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0) + int(time.time()))
        while True:
            try:
                picture = open_rgb(rng.choice(self.paths))
            except Exception:
                continue
            w, h = picture.size
            short = min(w, h)
            target = rng.uniform(256, 384) if self.part == 'sr1' else short * rng.uniform(0.5, 1.0)
            if short < 64:
                continue
            k = max(target, self.size) / short
            picture = picture.resize((max(self.size, round(w * k)), max(self.size, round(h * k))), Image.LANCZOS if k < 1 else Image.BICUBIC)
            w, h = picture.size
            for _ in range(1 if self.part == 'sr1' else 4):
                left, top = rng.randrange(w - self.size + 1), rng.randrange(h - self.size + 1)
                hr = picture.crop((left, top, left + self.size, top + self.size))
                if rng.random() < 0.5:
                    hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
                lr = hr.resize((self.size // 4, self.size // 4), Image.BOX) if self.part == 'sr1' else degrade(hr, 4, rng)
                yield to_tensor(lr), to_tensor(hr)


def held_out(paths, part, size, count, seed=7):
    """Fixed validation pairs (centre crops, fixed degradations)."""
    rng = random.Random(seed)
    lows, highs = [], []
    for path in paths[:count]:
        picture = open_rgb(path)
        w, h = picture.size
        k = (320 if part == 'sr1' else min(w, h) * 0.75) / min(w, h)
        picture = picture.resize((max(size, round(w * k)), max(size, round(h * k))), Image.LANCZOS)
        w, h = picture.size
        hr = picture.crop(((w - size) // 2, (h - size) // 2, (w - size) // 2 + size, (h - size) // 2 + size))
        lr = hr.resize((size // 4, size // 4), Image.BOX) if part == 'sr1' else degrade(hr, 4, rng)
        lows.append(to_tensor(lr))
        highs.append(to_tensor(hr))
    return torch.stack(lows), torch.stack(highs)


# ------------------------------------------------------------------------------------------------------ networks
def fourier(x, freqs):
    f = x[:, None] * freqs[None] * 2 * math.pi
    return torch.cat([f.cos(), f.sin()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * cout)
        self.norm2, self.conv2 = nn.GroupNorm(32, cout), nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(e)[:, :, None, None].chunk(2, 1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return (self.skip(x) + h) * math.sqrt(0.5)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = max(1, c // 64)
        self.norm, self.qkv, self.out = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        return (x + self.out(y)) * math.sqrt(0.5)


class SRUNet(nn.Module):
    """sr1: EDM U-Net on [c_in * noisy 256 picture, enlarged low-resolution picture]; attention at 1/8 size."""

    def __init__(self, channels=64, mults=(1, 2, 4, 4), blocks=2, attention_levels=(3,)):
        super().__init__()
        emb = channels * 4
        self.register_buffer('freqs', torch.randn(64) * 16, persistent=True)
        self.register_buffer('aug_freqs', torch.randn(32) * 16, persistent=True)
        self.noise = nn.Sequential(nn.Linear(128 + 64, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(6, channels, 3, padding=1)
        self.down, self.up, skips, ch = nn.ModuleList(), nn.ModuleList(), [channels], channels
        for level, mult in enumerate(mults):
            for _ in range(blocks):
                self.down.append(nn.ModuleList([ResBlock(ch, channels * mult, emb)] + ([Attention(channels * mult)] if level in attention_levels else [])))
                ch = channels * mult
                skips.append(ch)
            if level < len(mults) - 1:
                self.down.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                skips.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, emb), Attention(ch), ResBlock(ch, ch, emb)])
        for level, mult in reversed(list(enumerate(mults))):
            for _ in range(blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(ch + skips.pop(), channels * mult, emb)] + ([Attention(channels * mult)] if level in attention_levels else [])))
                ch = channels * mult
            if level > 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ch, ch, 3, padding=1)))
        self.out_norm, self.out = nn.GroupNorm(32, ch), nn.Conv2d(ch, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, c_noise, low, aug):
        e = F.silu(self.noise(torch.cat([fourier(c_noise, self.freqs), fourier(aug, self.aug_freqs)], 1)))
        h = self.inp(torch.cat([x, low], 1))
        hs = [h]
        for layer in self.down:
            if isinstance(layer, nn.ModuleList):
                h = layer[0](h, e)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer(h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        for layer in self.up:
            if isinstance(layer, nn.ModuleList):
                h = layer[0](torch.cat([h, hs.pop()], 1), e)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer(h)
        return self.out(F.silu(self.out_norm(h)))


def denoise(net, x, sigma, low, aug):
    s = sigma[:, None, None, None]
    c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
    c_out = s * SIGMA_DATA / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    c_in = 1 / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    return c_skip * x + c_out * net(c_in * x, sigma.log() / 4, low, aug).float()


def enlarge(low, factor=4):
    return F.interpolate(low, scale_factor=factor, mode='bicubic', align_corners=False).clamp(-1, 1)


@torch.no_grad()
def sr1_sample(net, low, steps=20, seed=0):
    """EDM Heun sampler; low is [-1, 1] at 1/4 size; returns [-1, 1]."""
    g = torch.Generator(device=low.device).manual_seed(seed)
    up = enlarge(low)
    aug = torch.full((low.shape[0],), AUG_USE, device=low.device)
    up = up + AUG_USE * torch.randn(up.shape, generator=g, device=low.device)
    t = torch.linspace(0, 1, steps, device=low.device)
    times = torch.cat([(SIGMA_MAX ** (1 / RHO) + t * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO, torch.zeros(1, device=low.device)])
    x = torch.randn(up.shape, generator=g, device=low.device) * times[0]
    for i in range(steps):
        t0, t1 = times[i], times[i + 1]
        d = (x - denoise(net, x, t0.expand(len(x)), up, aug)) / t0
        proposal = x + (t1 - t0) * d
        if t1 > 0:
            x = x + (t1 - t0) * (d + (proposal - denoise(net, proposal, t1.expand(len(x)), up, aug)) / t1) / 2
        else:
            x = proposal
    return x.clamp(-1, 1)


class Upscaler(nn.Module):
    """sr2: x4 residual upscaler (EDSR-like) added to a bicubic enlargement."""

    def __init__(self, channels=64, blocks=16):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.ModuleList(nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(True), nn.Conv2d(channels, channels, 3, padding=1))
                                  for _ in range(blocks))
        self.body_out = nn.Conv2d(channels, channels, 3, padding=1)
        self.up = nn.Sequential(nn.Conv2d(channels, 4 * channels, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.2, True),
                                nn.Conv2d(channels, 4 * channels, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.2, True),
                                nn.Conv2d(channels, channels, 3, padding=1), nn.LeakyReLU(0.2, True), nn.Conv2d(channels, 3, 3, padding=1))
        nn.init.zeros_(self.up[-1].weight)
        nn.init.zeros_(self.up[-1].bias)

    def forward(self, low):
        h = self.head(low)
        x = h
        for block in self.body:
            x = x + 0.2 * block(x)
        return enlarge(low) + self.up(h + self.body_out(x))


class Critic(nn.Module):
    """Small patch discriminator for sr2's optional late phase."""

    def __init__(self, c=64):
        super().__init__()
        layers, cin = [], 3
        for i, cout in enumerate((c, c * 2, c * 4, c * 4)):
            layers += [nn.utils.spectral_norm(nn.Conv2d(cin, cout, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, True)]
            cin = cout
        layers.append(nn.utils.spectral_norm(nn.Conv2d(cin, 1, 3, padding=1)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def frequency_loss(a, b):
    return (torch.fft.rfft2(a.float(), norm='ortho').abs() - torch.fft.rfft2(b.float(), norm='ortho').abs()).abs().mean()


def psnr(a, b):
    mse = ((a.clamp(-1, 1) - b) / 2).pow(2).mean((1, 2, 3))
    return (10 * torch.log10(1 / mse.clamp_min(1e-10))).mean().item()


def save_grid(rows, path):
    """rows: list of [-1, 1] tensors (n, 3, H, W) with the same H, W; one picture column per row item."""
    tiles = torch.cat([torch.cat(list(r), 2) for r in rows], 1)
    Image.fromarray(((tiles.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)).save(path)


# --------------------------------------------------------------------------------------------------------- train
def train(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    train_paths = find_images(args.images, 'train2017')
    val_paths = find_images(args.images, 'val2017')
    size = 256
    if args.part == 'sr1':
        net = SRUNet(args.channels).to(device)
    else:
        net = Upscaler(args.channels, args.blocks).to(device)
    ema = SRUNet(args.channels).to(device) if args.part == 'sr1' else Upscaler(args.channels, args.blocks).to(device)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    critic = Critic().to(device) if args.part == 'sr2' and args.gan_after_hours < args.hours else None
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=1e-4, betas=(0.0, 0.99)) if critic else None
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    progress = {'step': 0, 'seen': 0, 'hours': 0.0, 'sessions': 0}
    resume = sorted(glob.glob(os.path.join(args.resume_from or '/nonexistent', '**', out.name, 'checkpoint.pt'), recursive=True))
    for path in [out / 'checkpoint.pt'] + [Path(p) for p in resume]:
        if path.exists():
            state = torch.load(path, map_location=device, weights_only=True)
            net.load_state_dict(state['net']); ema.load_state_dict(state['ema']); opt.load_state_dict(state['opt'])
            if critic and 'critic' in state:
                critic.load_state_dict(state['critic']); opt_c.load_state_dict(state['opt_c'])
            progress = state['progress']
            print(json.dumps({'resumed': str(path), **progress}), flush=True)
            break
    progress['sessions'] += 1
    session_hours = progress['hours']
    params = sum(p.numel() for p in net.parameters())
    config = {k: v for k, v in vars(args).items() if k not in ('images', 'out', 'device', 'resume_from')}
    config['parameters'] = params
    (out / 'config.json').write_text(json.dumps(config, indent=1))
    print(json.dumps({'part': args.part, 'parameters': params, 'train_pictures': len(train_paths), 'val_pictures': len(val_paths)}), flush=True)
    loader = torch.utils.data.DataLoader(Pairs(train_paths, args.part, size, args.seed + progress['sessions']), batch_size=args.batch,
                                         num_workers=args.workers, pin_memory=device.type == 'cuda', persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers else None)
    val_low, val_high = held_out(val_paths, args.part, size, args.val)
    val_low, val_high = val_low.to(device), val_high.to(device)
    metrics = open(out / 'metrics.jsonl', 'a')

    def evaluate():
        net.eval()
        report = {'step': progress['step']}
        with torch.no_grad(), torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
            if args.part == 'sr1':
                g = torch.Generator(device=device).manual_seed(1)
                losses = []
                for sigma in (0.05, 0.3, 1.0, 3.0):
                    noise = torch.randn(val_high.shape, generator=g, device=device)
                    total = 0.0
                    for i in range(0, len(val_low), 16):  # chunks: a whole 256 x 256 batch does not fit next to training
                        high, low = val_high[i:i + 16], val_low[i:i + 16]
                        s = torch.full((len(low),), sigma, device=device)
                        pred = denoise(ema, high + noise[i:i + 16] * sigma, s, enlarge(low), torch.zeros_like(s))
                        total += ((pred.float() - high) ** 2).sum().item()
                    losses.append(total / val_high.numel())
                report['val_mse'] = [round(v, 5) for v in losses]
                shown = sr1_sample(ema, val_low[:8], steps=args.sample_steps)
                report['psnr_sample'] = round(psnr(shown, val_high[:8]), 3)
                report['psnr_bicubic'] = round(psnr(enlarge(val_low[:8]), val_high[:8]), 3)
                save_grid([enlarge(val_low[:8]), shown, val_high[:8]], out / f"samples-{progress['step']:07d}.png")
            else:
                pred = torch.cat([ema(val_low[i:i + 16]).float() for i in range(0, len(val_low), 16)])
                report['psnr'] = round(psnr(pred, val_high), 3)
                report['psnr_bicubic'] = round(psnr(enlarge(val_low), val_high), 3)
                save_grid([enlarge(val_low[:8]), pred[:8], val_high[:8]], out / f"samples-{progress['step']:07d}.png")
        net.train()
        metrics.write(json.dumps(report) + '\n'); metrics.flush()
        print(json.dumps(report), flush=True)
        return report

    def save():
        progress['hours'] = round(session_hours + (time.time() - started) / 3600, 3)
        state = {'net': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'progress': progress}
        if critic:
            state.update(critic=critic.state_dict(), opt_c=opt_c.state_dict())
        torch.save(state, out / 'checkpoint.tmp')
        os.replace(out / 'checkpoint.tmp', out / 'checkpoint.pt')
        torch.save(ema.state_dict(), out / 'ema.tmp')
        os.replace(out / 'ema.tmp', out / 'ema.pt')
        (out / 'progress.json').write_text(json.dumps(progress))

    report, last_save, sums = None, time.time(), {'loss': 0.0, 'n': 0, 'gan': 0.0}
    beta = 0.5 ** (args.batch / (args.ema_kimg * 1000))
    for low, high in loader:
        low, high = low.to(device, non_blocking=True), high.to(device, non_blocking=True)
        lr = args.lr * min(1.0, (progress['step'] + 1) / args.warmup)
        for group in opt.param_groups:
            group['lr'] = lr
        gan_on = critic is not None and (time.time() - started) / 3600 + session_hours >= args.gan_after_hours
        with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
            if args.part == 'sr1':
                sigma = (torch.randn(len(high), device=device) * P_STD + P_MEAN).exp()
                aug = torch.rand(len(high), device=device) * AUG_TRAIN_MAX
                up = enlarge(low) + aug[:, None, None, None] * torch.randn_like(high)
                weight = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
                pred = denoise(net, high + torch.randn_like(high) * sigma[:, None, None, None], sigma, up, aug)
                loss = (weight[:, None, None, None] * (pred - high) ** 2).mean()
            else:
                pred = net(low).float()
                loss = (pred - high).abs().mean() + 0.05 * frequency_loss(pred, high)
                if gan_on:
                    adv = F.softplus(-critic(pred)).mean()
                    loss = loss + args.gan_weight * adv
                    sums['gan'] += adv.item()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if gan_on:
            with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
                c_loss = F.softplus(critic(pred.detach())).mean() + F.softplus(-critic(high)).mean()
            opt_c.zero_grad(set_to_none=True)
            c_loss.backward()
            opt_c.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), net.parameters()):
                e.lerp_(p, 1 - beta)
            for e, b in zip(ema.buffers(), net.buffers()):
                e.copy_(b)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Nonfinite loss at step {progress['step']}")
        progress['step'] += 1
        progress['seen'] += len(high)
        sums['loss'] += loss.item(); sums['n'] += 1
        if progress['step'] % 200 == 0:
            row = {'step': progress['step'], 'loss': round(sums['loss'] / sums['n'], 5), 'lr': lr,
                   'pictures_per_second': round(progress['seen'] / max(1, time.time() - started), 1), 'gan': round(sums['gan'] / sums['n'], 4) if gan_on else None}
            metrics.write(json.dumps(row) + '\n'); metrics.flush()
            print(json.dumps(row), flush=True)
            sums = {'loss': 0.0, 'n': 0, 'gan': 0.0}
        out_of_time = (time.time() - started) / 3600 > args.hours or (out / 'STOP').exists() or (args.max_steps and progress['step'] >= args.max_steps)
        if progress['step'] % args.eval_every == 0 or out_of_time:
            report = evaluate()
        if out_of_time or time.time() - last_save > args.save_minutes * 60:
            save(); last_save = time.time()
        if out_of_time:
            break
    (out / 'status.json').write_text(json.dumps({'part': args.part, 'step': progress['step'], 'seen': progress['seen'], 'hours': progress['hours'],
                                                 'parameters': params, 'last_eval': report, 'released': False}, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('part', choices=['sr1', 'sr2'])
    p.add_argument('--images', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--resume-from', help='folder holding an earlier session output (searched for <out name>/checkpoint.pt)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--hours', type=float, default=10.0)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--channels', type=int, default=64)
    p.add_argument('--blocks', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--ema-kimg', type=float, default=50.0)
    p.add_argument('--gan-after-hours', type=float, default=1e9)
    p.add_argument('--gan-weight', type=float, default=0.005)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--val', type=int, default=64)
    p.add_argument('--eval-every', type=int, default=4000)
    p.add_argument('--sample-steps', type=int, default=20)
    p.add_argument('--save-minutes', type=float, default=30)
    p.add_argument('--seed', type=int, default=2028)
    train(p.parse_args())


if __name__ == '__main__':
    main()
