"""Time a few real training steps per setting on one GPU and pick the fastest one that fits and stays finite.

Settings differ only in speed/memory (precision, videos per micro-step, activation checkpointing); the model,
loss and data are unchanged. float16 must beat float32 by 15% to be chosen, since it adds overflow risk.
"""
import argparse
import json
import math
import time

import torch

from data import CLUSTERS
from model import VideoUNet, loss

CANDIDATES = [('fp16', 4, False), ('fp16', 4, True), ('fp16', 2, False),
              ('fp32', 4, True), ('fp32', 2, False), ('fp32', 2, True), ('fp32', 1, True)]


def measure(config, precision, batch, checkpointing, device, steps=10, warm=3, limit_gib=11.5):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    model = optimizer = None
    try:
        model = VideoUNet(config).to(device); model.checkpointing = checkpointing; model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        amp = precision == 'fp16'
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
        g = torch.Generator(device=device).manual_seed(5)
        size = config['size']
        x = torch.rand(batch, 3, config['frames'], size, size, device=device, generator=g) * 2 - 1
        y = torch.randint(0, len(CLUSTERS), (batch,), device=device, generator=g)
        finite = True
        for i in range(warm + steps):
            if i == warm:
                torch.cuda.synchronize(device); started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                value = loss(model, x, y)
            scaler.scale(value).backward(); scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer); scaler.update()
            finite = finite and math.isfinite(float(value)) and (i < warm or math.isfinite(float(norm)))
        torch.cuda.synchronize(device)
        seconds = (time.perf_counter() - started) / steps
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
        return dict(precision=precision, batch=batch, checkpointing=checkpointing, seconds_per_step=round(seconds, 4),
                    seconds_per_video=round(seconds / batch, 4), peak_gib=round(peak, 2), finite=finite,
                    ok=finite and peak <= limit_gib)
    except torch.cuda.OutOfMemoryError:
        return dict(precision=precision, batch=batch, checkpointing=checkpointing, ok=False, error='out_of_memory')
    finally:
        del model, optimizer
        torch.cuda.empty_cache()


def choose(results):
    usable = [r for r in results if r['ok']]
    if not usable:
        raise RuntimeError('No training setting fits this GPU')
    best = {p: min((r for r in usable if r['precision'] == p), key=lambda r: r['seconds_per_video'], default=None)
            for p in ('fp16', 'fp32')}
    if best['fp32'] is None or (best['fp16'] and best['fp16']['seconds_per_video'] < .85 * best['fp32']['seconds_per_video']):
        return best['fp16'], best['fp32']
    return best['fp32'], best['fp32']


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args()
    config = dict(size=64, frames=16, fps=8, clusters=CLUSTERS, channels=128, mults=[1, 2, 2, 4], blocks=2,
                  attention=[16, 8], dropout=.1)
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    results = []
    for candidate in CANDIDATES:
        results.append(measure(config, *candidate, device))
        print(json.dumps(dict(phase='bench', **results[-1])), flush=True)
    chosen, fallback = choose(results)
    report = dict(results=results, chosen=chosen, fallback=fallback)
    with open(a.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(phase='bench_chosen', chosen=chosen, fallback=fallback)), flush=True)
