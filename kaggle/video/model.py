"""Factorized spatial/temporal RGB diffusion. No external weights or video tokenizer."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.append(str(Path(__file__).resolve().parents[1]))
from kani_pixels_v3 import UNet, Block, SIGMA_DATA, SIGMA_MIN, SIGMA_MAX, RHO, P_MEAN, P_STD


class Temporal(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.reduce = nn.Conv3d(channels, channels // 2, 1)
        self.motion = nn.Conv3d(channels // 2, channels // 2, (3, 1, 1), padding=(1, 0, 0))
        self.out = nn.Conv3d(channels // 2, channels, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, batch, frames):
        _, c, h, w = x.shape
        video = x.reshape(batch, frames, c, h, w).transpose(1, 2)
        update = self.out(F.silu(self.motion(F.silu(self.reduce(self.norm(video))))))
        return (video + update).transpose(1, 2).reshape(batch * frames, c, h, w)


class VideoUNet(UNet):
    def __init__(self, config):
        super().__init__(config['size'], len(config['clusters']), config['channels'], config['mults'],
                         config['blocks'], config['attention'], config['dropout'])
        self.config, self.frames = config, config['frames']
        self.checkpointing = True  # training-time memory/speed trade; not part of the saved architecture
        self.frame_position = nn.Parameter(torch.zeros(self.frames, config['channels'] * 4))
        self.temporal = nn.ModuleDict({f'{name}{i}': Temporal(layer.conv2.out_channels)
                                      for name in ('down', 'mid', 'up') for i, layer in enumerate(getattr(self, name)) if isinstance(layer, Block)})

    def block(self, layer, temporal, h, e, batch):
        return temporal(layer(h, e), batch, self.frames)

    def forward(self, x, c_noise, labels):
        b, c, t, height, width = x.shape
        if (c, t, height, width) != (3, self.frames, self.config['size'], self.config['size']):
            raise ValueError('Video shape must match model config')
        e = self.noise(self.fourier(c_noise)) + self.condition(labels)
        e = F.silu(e[:, None] + self.frame_position[None]).reshape(b * t, -1)
        h = self.inp(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, height, width))

        def run(name, i, layer, h):
            if not isinstance(layer, Block):
                return layer(h)
            temporal = self.temporal[f'{name}{i}']
            return checkpoint(self.block, layer, temporal, h, e, b, use_reentrant=False) if self.training and self.checkpointing else self.block(layer, temporal, h, e, b)

        skips = [h]
        for i, layer in enumerate(self.down):
            h = run('down', i, layer, h); skips.append(h)
        for i, layer in enumerate(self.mid):
            h = run('mid', i, layer, h)
        for i, layer in enumerate(self.up):
            h = run('up', i, layer, torch.cat([h, skips.pop()], 1) if isinstance(layer, Block) else h)
        out = self.out(F.silu(self.out_norm(h)))
        return out.reshape(b, t, 3, height, width).permute(0, 2, 1, 3, 4)


def denoise(net, x, sigma, labels):
    s = sigma.float().reshape(-1, 1, 1, 1, 1)
    skip = SIGMA_DATA ** 2 / (s.square() + SIGMA_DATA ** 2)
    output = s * SIGMA_DATA / (s.square() + SIGMA_DATA ** 2).sqrt()
    scaled = x / (s.square() + SIGMA_DATA ** 2).sqrt()
    return skip * x + output * net(scaled, s.flatten().log() / 4, labels).float()


def loss(net, x, labels, sigma=None, noise=None):
    sigma = (torch.randn(len(x), device=x.device) * P_STD + P_MEAN).exp() if sigma is None else sigma
    noise = torch.randn_like(x) if noise is None else noise
    weight = ((sigma.square() + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA).square())[:, None, None, None, None]
    prediction = denoise(net, x + noise * sigma[:, None, None, None, None], sigma, labels)
    return (weight * (prediction - x).square()).mean()


@torch.no_grad()
def sample(net, label, steps=32, guidance=2., seed=811):
    if steps < 2:
        raise ValueError('At least two sampling steps required')
    net.eval()
    device = next(net.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    size = net.config['size']
    x = torch.randn(1, 3, net.frames, size, size, generator=rng, device=device) * SIGMA_MAX
    times = (SIGMA_MAX ** (1 / RHO) + torch.linspace(0, 1, steps, dtype=torch.float64) *
             (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    times = times.tolist() + [0.]
    y, null = torch.tensor([label], device=device), torch.tensor([net.classes], device=device)

    def guided(value, sigma):
        s = torch.full((1,), sigma, device=device)
        # Sequential CFG keeps the video batch within T4 memory.
        uncond = denoise(net, value, s, null)
        return uncond + guidance * (denoise(net, value, s, y) - uncond)

    for current, following in zip(times, times[1:]):
        d = (x - guided(x, current)) / current
        nxt = x + (following - current) * d
        if following:
            nxt = x + (following - current) * (d + (nxt - guided(nxt, following)) / following) / 2
        if not torch.isfinite(nxt).all():
            raise RuntimeError('Nonfinite generated video')
        x = nxt
    return x.clamp(-1, 1).cpu()
