"""Kani Pixels Broad: continue our own Pixels v3 image denoiser with a new caption encoder, so it draws from text.

See kaggle/pixels_broad/README.md for the data, the Kaggle kernel and how to run it.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - New layers start from random weights while the parent's layers are already trained. --text-lr-mult gives the new
#   caption encoder a higher learning rate so it catches up without wrecking the parent.
# - Deduplicate images across splits before training (this script hashes resized pixels). Duplicates in the test set
#   make scores look better than they are.
# - Do not flip images when captions mention direction ("on the left"). A flip makes the caption wrong.
# - Drop the caption on a share of the steps (15% here). That is what lets classifier-free guidance work at sampling
#   time.
# - --max-host-gib saves and stops before Kaggle's machine runs out of RAM, which otherwise kills the run without a
#   checkpoint.

import argparse
import copy
import gc
import resource
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import io
import json
import math
from pathlib import Path
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

import torch.nn.functional as F

from kani_pixels_v3 import UNet, Block, denoise, edm_loss, SIGMA_MIN, SIGMA_MAX, RHO
from tokenizer import BPETokenizer, PAD, BOS, EOS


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
COCO = 'https://s3.amazonaws.com/images.cocodataset.org'


def tokens(text, tokenizer, context):
    return ([BOS] + tokenizer.encode(text.strip())[:context - 2] + [EOS] + [PAD] * context)[:context]


class CrossAttention(nn.Module):
    """v3: each image position looks at every caption word. v1/v2 squeezed the caption into one vector and the model
    learned to ignore it (matched vs shuffled caption loss equal to 4 digits after 4,000 steps)."""

    def __init__(self, channels, text_width):
        super().__init__()
        self.heads = max(1, channels // 64)
        self.norm = nn.GroupNorm(32, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.kv = nn.Linear(text_width, channels * 2)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)  # starts as a no-op, so the warm-started U-Net is unchanged at step 0
        nn.init.zeros_(self.out.bias)

    def forward(self, x, words, keep):
        b, c, h, w = x.shape
        d = c // self.heads
        q = self.q(self.norm(x)).reshape(b, self.heads, d, h * w).transpose(2, 3)
        k, v = self.kv(words).reshape(b, -1, 2, self.heads, d).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        return x + self.out(y.transpose(2, 3).reshape(b, c, h, w))


class CaptionUNet(UNet):
    def __init__(self, config):
        super().__init__(config['size'], 0, config['channels'], config['mults'],
                         config['blocks'], config['attention'], config['dropout'])
        width = config.get('text_width', 256)
        self.text_embedding = nn.Embedding(config['vocab_size'], width, padding_idx=PAD)
        self.text_position = nn.Parameter(torch.randn(config['context'], width) * .01)
        layer = nn.TransformerEncoderLayer(width, config.get('text_heads', 8), width * 4,
                                           dropout=.1, batch_first=True, norm_first=True)
        self.text_encoder = nn.TransformerEncoder(layer, config.get('text_layers', 4),
                                                 norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.text_projection = nn.Linear(width, config['channels'] * 4)
        nn.init.normal_(self.text_projection.weight, std=.02)  # v2: ~0.02, v1's 0.01 left captions nearly silent
        nn.init.zeros_(self.text_projection.bias)
        self.label.requires_grad_(False)
        # Cross-attention after every block that has self-attention (named text_* so the new layers train at the
        # caption encoder's faster rate and warm_start accepts them as new).
        self.text_cross = nn.ModuleDict()
        for name, layers in (('down', self.down), ('mid', self.mid), ('up', self.up)):
            for i, layer in enumerate(layers):
                if isinstance(layer, Block) and layer.attention is not None:
                    self.text_cross[f'{name}{i}'] = CrossAttention(layer.conv2.out_channels, width)

    def encode_text(self, ids):
        mask = ids == PAD
        h = self.text_embedding(ids) + self.text_position[:ids.shape[1]]
        h = self.text_encoder(h, src_key_padding_mask=mask)
        present = (~mask).unsqueeze(-1)
        pooled = (h * present).sum(1) / present.sum(1).clamp(min=1)
        return self.label.weight[0] + self.text_projection(pooled), h, ~mask

    def condition(self, ids):
        return self.encode_text(ids)[0]

    def forward(self, x, c_noise, ids):
        pooled, words, keep = self.encode_text(ids)
        e = F.silu(self.noise(self.fourier(c_noise)) + pooled)

        def run(name, i, layer, h):
            h = layer(h, e)
            cross = self.text_cross[f'{name}{i}'] if f'{name}{i}' in self.text_cross else None
            return cross(h, words, keep) if cross is not None else h

        h = self.inp(x)
        hs = [h]
        for i, layer in enumerate(self.down):
            h = run('down', i, layer, h) if isinstance(layer, Block) else layer(h)
            hs.append(h)
        for i, layer in enumerate(self.mid):
            h = run('mid', i, layer, h)
        for i, layer in enumerate(self.up):
            h = run('up', i, layer, torch.cat([h, hs.pop()], dim=1)) if isinstance(layer, Block) else layer(h)
        return self.out(F.silu(self.out_norm(h)))


def warm_start(model, parent):
    with np.load(parent, allow_pickle=False) as arrays:
        source = {k: torch.from_numpy(arrays[k].copy()) for k in arrays.files}
    source['label.weight'] = source['label.weight'][-1:].clone()
    missing, unexpected = model.load_state_dict(source, strict=False)
    if unexpected or any(not k.startswith('text_') for k in missing):
        raise ValueError(f'Parent architecture mismatch: {missing}, {unexpected}')
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError('Parent contains nonfinite weights')


def prepare(folder, train_limit=80000, heldout_limit=1000, hours=1.5):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'manifest.json').exists():
        return
    deadline = time.time() + hours * 3600
    archive = folder / 'annotations.zip'
    urllib.request.urlretrieve(COCO + '/annotations/annotations_trainval2017.zip', archive)
    jobs = []
    with zipfile.ZipFile(archive) as z:
        for split, limit in [('val2017', heldout_limit), ('train2017', train_limit)]:
            captions = json.loads(z.read(f'annotations/captions_{split}.json'))
            instances = json.loads(z.read(f'annotations/instances_{split}.json'))
            names = {r['id']: r['name'] for r in instances['categories']}
            categories, texts = {}, {}
            for r in instances['annotations']:
                categories.setdefault(r['image_id'], set()).add(names[r['category_id']])
            for r in captions['annotations']:
                text = ' '.join(r['caption'].split())
                if text:
                    texts.setdefault(r['image_id'], []).append(text)
            licenses = {r['id']: r for r in captions['licenses']}
            images = [r for r in captions['images'] if r['id'] in texts]
            np.random.default_rng(42).shuffle(images)
            for i, row in enumerate(images[:limit]):
                jobs.append(dict(source_split=split, source_id=row['id'],
                                 split='train' if split == 'train2017' else ('validation' if i % 2 == 0 else 'test'),
                                 captions=list(dict.fromkeys(texts[row['id']])),
                                 categories=sorted(categories.get(row['id'], [])),
                                 url=f"{COCO}/{split}/{row['file_name']}",
                                 attribution=row.get('flickr_url'), license=licenses[row['license']]))
            del instances, captions
    archive.unlink()
    pixels = np.lib.format.open_memmap(folder / 'images.npy', mode='w+', dtype=np.uint8,
                                      shape=(len(jobs), 64, 64, 3))

    def download(row):
        if time.time() >= deadline:
            return None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(row['url'], timeout=20) as response:
                    data = response.read(20_000_001)
                if len(data) > 20_000_000:
                    return None
                with Image.open(io.BytesIO(data)) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    if min(im.size) < 64:
                        return None
                    im = ImageOps.fit(im, (64, 64), method=Image.Resampling.LANCZOS)  # v2: centre crop; v1's grey padding was learned as bars
                    return row, np.asarray(im).copy()
            except Exception:
                if attempt == 2 or time.time() >= deadline:
                    return None

    hashes, counts, coverage, accepted = set(), Counter(), Counter(), 0
    with (folder / 'index.jsonl').open('w') as index, ThreadPoolExecutor(max_workers=24) as pool:
        for result in pool.map(download, jobs):
            if result is None:
                continue
            row, picture = result
            digest = hashlib.sha256(picture.tobytes()).hexdigest()
            if digest in hashes:
                continue
            hashes.add(digest)
            pixels[accepted] = picture
            row.update(index=accepted, sha256=digest)
            index.write(json.dumps(row) + '\n')
            counts[row['split']] += 1
            if row['split'] == 'train':
                coverage.update(row['categories'])
            accepted += 1
            if accepted % 1000 == 0:
                print(json.dumps(dict(phase='data', accepted=accepted, counts=dict(counts))), flush=True)
    pixels.flush()
    if counts['train'] < 5000 or min(counts['validation'], counts['test']) < 100 or len(coverage) < 70:
        raise RuntimeError(f'Insufficient data coverage: {counts}, {len(coverage)} categories')
    manifest = dict(format='kani-pixels-captions-v1', source='COCO 2017 captions and instances',
                    size=64, counts=dict(counts), training_category_images=dict(coverage),
                    index_sha256=hashlib.sha256((folder / 'index.jsonl').read_bytes()).hexdigest(),
                    preprocessing='centre-cropped to square, no horizontal flips',
                    licenses='Per-image source URL, attribution and original license retained in index.jsonl')
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(phase='data_ready', **manifest)), flush=True)


class Corpus:
    def __init__(self, folder, tokenizer, context):
        folder = Path(folder)
        self.images = np.load(folder / 'images.npy', mmap_mode='r')
        self.manifest = json.loads((folder / 'manifest.json').read_text())
        digest = hashlib.sha256((folder / 'index.jsonl').read_bytes()).hexdigest()
        if digest != self.manifest['index_sha256']:
            raise ValueError('Data index changed')
        self.rows = [json.loads(line) for line in (folder / 'index.jsonl').read_text().splitlines()]
        self.ids = {split: np.array([i for i, r in enumerate(self.rows) if r['split'] == split])
                    for split in ['train', 'validation', 'test']}
        self.captions = [np.array([tokens(t, tokenizer, context) for t in r['captions']], dtype=np.int64) for r in self.rows]

    def batch(self, ids, device, rng=None):
        rows = [self.rows[int(i)]['index'] for i in ids]
        x = torch.from_numpy(self.images[rows].copy()).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        text = np.stack([self.captions[int(i)][int(rng.integers(len(self.captions[int(i)]))) if rng is not None else 0]
                         for i in ids])
        return x, torch.from_numpy(text).to(device)


def precision(device):
    if device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def finite(value, label):
    number = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
    if not math.isfinite(number):
        raise RuntimeError(f'Nonfinite {label}; weights not released')
    return number


@torch.no_grad()
def evaluate(model, corpus, device, split='validation', limit=128, batch=4, sigma_fixed=None):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(123)
    selected = corpus.ids[split][:limit]
    if not len(selected):
        raise ValueError(f'No {split} examples')
    total = wrong_total = 0.
    for start in range(0, len(selected), batch):
        ids = selected[start:start + batch]
        x, y = corpus.batch(ids, device)
        wrong_ids = corpus.ids[split][(np.arange(start, start + len(ids)) + 17) % len(corpus.ids[split])]
        _, wrong = corpus.batch(wrong_ids, device)
        sigma = (torch.randn(len(x), device=device, generator=rng) * 1.2 - 1.2).exp()
        if sigma_fixed is not None:
            sigma = torch.full_like(sigma, sigma_fixed)
        noisy = x + torch.randn(x.shape, device=device, generator=rng) * sigma[:, None, None, None]
        weight = ((sigma ** 2 + .25) / (.5 * sigma) ** 2)[:, None, None, None]
        with precision(device):
            loss = (weight * (denoise(model, noisy, sigma, y) - x) ** 2).mean()
            wrong_loss = (weight * (denoise(model, noisy, sigma, wrong) - x) ** 2).mean()
        total += finite(loss, f'{split} loss') * len(x)
        wrong_total += finite(wrong_loss, f'{split} shuffled-caption loss') * len(x)
    result = dict(loss=total / len(selected), shuffled_caption_loss=wrong_total / len(selected), examples=len(selected))
    if sigma_fixed is None:
        # Most of the usual noise levels are low, where the picture itself gives the answer and the caption barely
        # helps; at sigma 2.5 the caption must say what goes where.
        high = evaluate(model, corpus, device, split, limit, batch, sigma_fixed=2.5)
        result.update(high_noise_loss=high['loss'], high_noise_shuffled_loss=high['shuffled_caption_loss'],
                      high_noise_gap=(high['shuffled_caption_loss'] - high['loss']) / high['shuffled_caption_loss'])
    return result


@torch.no_grad()
def samples(model, tokenizer, config, device, path, steps=16):
    model.eval()
    y = torch.tensor([tokens(p, tokenizer, config['context']) for p in PROMPTS], device=device)
    empty = torch.tensor([tokens('', tokenizer, config['context'])] * len(y), device=device)
    times = torch.linspace(0, 1, steps, dtype=torch.float64)
    times = (SIGMA_MAX ** (1 / RHO) + times * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    times = times.tolist() + [0.]
    pictures = []
    for i in range(len(y)):
        generator = torch.Generator(device=device).manual_seed(42)
        x = torch.randn((1, 3, config['size'], config['size']), generator=generator, device=device) * times[0]

        def guided(value, sigma):
            with precision(device):
                both = denoise(model, torch.cat([value, value]), torch.full((2,), sigma, device=device),
                               torch.cat([y[i:i + 1], empty[i:i + 1]]))
            a, b = both.chunk(2)
            return b + 2 * (a - b)

        for t, nxt in zip(times, times[1:]):
            d = (x - guided(x, t)) / t
            proposal = x + (nxt - t) * d
            if nxt > 0:
                proposal = x + (nxt - t) * (d + (proposal - guided(proposal, nxt)) / nxt) / 2
            x = proposal
        if not torch.isfinite(x).all():
            raise RuntimeError('Nonfinite sample')
        pictures.append(((x[0].clamp(-1, 1).permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).astype(np.uint8))
    grid = np.concatenate([np.concatenate(pictures[:4], axis=1), np.concatenate(pictures[4:], axis=1)], axis=0)
    Image.fromarray(grid).resize((config['size'] * 16, config['size'] * 8)).save(path)


def host_gib():
    """Memory the process holds now (Linux); 0 where /proc is missing."""
    try:
        return int(Path('/proc/self/statm').read_text().split()[1]) * resource.getpagesize() / 1024 ** 3
    except (OSError, ValueError, IndexError):
        return 0.


def atomic_save(value, path):
    temporary = path.with_suffix('.writing')
    torch.save(value, temporary)
    temporary.replace(path)


def train(args, deadline):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('Use Kaggle GPU; this run must not train on the Mac')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config = json.loads(args.parent.with_suffix('.json').read_text())
    tokenizer_data = json.loads(args.tokenizer.read_text())
    tokenizer = BPETokenizer(tokenizer_data['merges'], tokenizer_data.get('version', 1))
    config.update(model='Kani Pixels Broad v3', cross_attention=True, context=96, vocab_size=tokenizer.vocab_size,
                  text_width=256, text_heads=8, text_layers=4)
    corpus = Corpus(args.data, tokenizer, config['context'])
    null = torch.tensor(tokens('', tokenizer, config['context']), device=device)
    net = CaptionUNet(config)
    if not args.resume:
        warm_start(net, args.parent)
    net = net.to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    text = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith('text_')]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith('text_')]
    # v2: the caption encoder is new and must learn fast; the U-Net is already trained (v1 used one small rate and the
    # captions changed almost nothing: matched 0.14435 vs shuffled 0.14445 test loss).
    optimizer = torch.optim.AdamW([dict(params=rest, lr=args.lr, base=args.lr),
                                   dict(params=text, lr=args.lr * args.text_lr_mult, base=args.lr * args.text_lr_mult)], weight_decay=.01)
    rng = np.random.default_rng(42)
    step, seen = 0, 0
    run = args.out
    run.mkdir(parents=True, exist_ok=True)
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved['data_sha256'] != corpus.manifest['index_sha256'] or saved['config'] != config:
            raise ValueError('Resume data or architecture mismatch')
        if saved['training'] != dict(lr=args.lr, batch=args.batch, accumulate=args.accumulate, text_lr_mult=args.text_lr_mult):
            raise ValueError('Resume optimizer settings mismatch')
        net.load_state_dict(saved['net']); ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = json.loads(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        step, seen = saved['step'], saved['images_seen']
        del saved
        gc.collect()
        print(json.dumps(dict(phase='checkpoint_restored', step=step, images_seen=seen,
                              target_steps=args.steps, checkpoint=str(args.resume))), flush=True)
    # v3: one GPU. v1 and v2 split batches of 8 across two T4s with DataParallel; the second GPU did almost nothing
    # (0.02 GiB) and host memory grew ~6 MB a step until the process was killed near step 4,000.
    parallel = net
    (run / 'tokenizer.json').write_text(json.dumps(tokenizer_data))
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    (run / 'prompts.json').write_text(json.dumps(PROMPTS, indent=2))

    def save():
        atomic_save(dict(net=net.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                         step=step, images_seen=seen, config=config, data_sha256=corpus.manifest['index_sha256'],
                         training=dict(lr=args.lr, batch=args.batch, accumulate=args.accumulate, text_lr_mult=args.text_lr_mult),
                         numpy_rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all()), run / 'checkpoint.pt')

    baseline = evaluate(ema, corpus, device)
    print(json.dumps(dict(phase='baseline', step=step, precision='bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp32',
                          parameters=sum(p.numel() for p in net.parameters()),
                          gpus=torch.cuda.device_count(), effective_batch=args.batch * args.accumulate, **baseline)), flush=True)
    (run / 'baseline.json').write_text(json.dumps(baseline))
    start, window, loss_sum, count = time.time(), time.time(), 0., 0
    metrics = baseline
    try:
        while step < args.steps and time.time() < deadline - 300 and host_gib() < args.max_host_gib:
            net.train()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group['lr'] = group['base'] * min(1., (step + 1) / 300)
            for _ in range(args.accumulate):
                ids = rng.choice(corpus.ids['train'], args.batch)
                x, y = corpus.batch(ids, device, rng)
                y = torch.where(torch.rand((len(y), 1), device=device) < .15, null, y)
                with precision(device):
                    loss = edm_loss(parallel, x, y)
                finite(loss, 'training loss')
                (loss / args.accumulate).backward()
                loss_sum += float(loss.detach()); count += 1
            finite(nn.utils.clip_grad_norm_(net.parameters(), 1.), 'gradient norm')
            optimizer.step()
            step += 1
            seen += args.batch * args.accumulate
            beta = .5 ** ((args.batch * args.accumulate) / max(1000, min(10000, seen * .05)))
            with torch.no_grad():
                for e, p in zip(ema.parameters(), net.parameters()):
                    e.lerp_(p, 1 - beta)
            if step % 250 == 0:
                metrics = evaluate(ema, corpus, device)
                print(json.dumps(dict(phase='validation', step=step, **metrics)), flush=True)
            if step == 1 or step % 100 == 0:
                save()
            if step % 500 == 0:
                samples(ema, tokenizer, config, device, run / f'samples-{step:06d}.png')
            if step == 1 or step % 20 == 0:
                status = dict(state='running', step=step, total_steps=args.steps, images_seen=seen,
                              loss=loss_sum / count, validation=metrics,
                              images_per_second=count * args.batch / max(.001, time.time() - window),
                              hours_left=max(0, deadline - time.time()) / 3600, released=False)
                status.update(session_hours_remaining=status['hours_left'], host_gib=round(host_gib(), 2),
                              peak_host_ram_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2),
                              gpu_allocated_gib=[round(torch.cuda.memory_allocated(i) / 1024 ** 3, 3)
                                                 for i in range(torch.cuda.device_count())])
                print(json.dumps(status), flush=True)
                (run / 'status.json').write_text(json.dumps(status, indent=2))
                window, loss_sum, count = time.time(), 0., 0
        save()
        metrics = evaluate(ema, corpus, device, split='test', limit=256)
        (run / 'test.json').write_text(json.dumps(metrics, indent=2))
        samples(ema, tokenizer, config, device, run / 'samples-final.png')
        arrays = {k: v.detach().float().cpu().numpy() for k, v in ema.state_dict().items()}
        with (run / 'kani-pixels-broad.npz.writing').open('wb') as f:
            np.savez_compressed(f, **arrays)
        (run / 'kani-pixels-broad.npz.writing').replace(run / 'kani-pixels-broad.npz')
        # v2 gate: the caption must matter. v1 had matched 0.14435 vs shuffled 0.14445 (0.07% gap) and drew one scene for
        # every prompt. Require the right caption to lower the held-out loss by at least 1%.
        gap = (metrics['shuffled_caption_loss'] - metrics['loss']) / metrics['shuffled_caption_loss']
        state = dict(state='complete' if step == args.steps else 'session_finished', step=step, total_steps=args.steps,
                     images_seen=seen, test=metrics, released=False, caption_gap=gap,
                     high_noise_caption_gap=metrics['high_noise_gap'],
                     captions_matter=gap >= .01 or metrics['high_noise_gap'] >= .05,
                     stopped_for_memory=host_gib() >= args.max_host_gib,
                     review='Inspect sample grids and unseen prompts before deployment; denoising loss alone does not prove image quality.')
        (run / 'status.json').write_text(json.dumps(state, indent=2))
        print(json.dumps(state), flush=True)
    except Exception as error:
        (run / 'status.json').write_text(json.dumps(dict(state='failed', step=step, released=False, error=str(error))))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('/kaggle/working/broad-data'))
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working/pixels-broad'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--hours', type=float, default=9.5)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--accumulate', type=int, default=1)
    parser.add_argument('--max-host-gib', type=float, default=22.0, help='save and stop cleanly above this much host memory')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--text-lr-mult', type=float, default=10.0, help='learning rate of the new caption encoder, as a multiple of --lr')
    parser.add_argument('--images', type=int, default=80000)
    args = parser.parse_args()
    deadline = time.time() + args.hours * 3600
    try:
        prepare(args.data, args.images, hours=min(1.5, args.hours / 3))
        train(args, deadline)
    except Exception as error:
        args.out.mkdir(parents=True, exist_ok=True)
        if not (args.out / 'status.json').exists():
            (args.out / 'status.json').write_text(json.dumps(dict(state='failed', released=False, error=str(error))))
        raise


if __name__ == '__main__':
    main()
