"""Compact, from-scratch text/point-cloud conditioned implicit surface pilot.

Training uses real geometry. Browser inference needs only TextEncoder and Field;
there is no Python service, remote inference, or retrieval of a training mesh.
This is an experimental candidate, not a print-quality certification.
"""
import re

import torch
from torch import nn

LATENT = 128
TOKENS = 64


def words(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def tokenize(text, vocabulary):
    ids = [vocabulary.get(word, 1) for word in words(text)[:TOKENS]]
    return ids + [0] * (TOKENS - len(ids))


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                    nn.Linear(128, 256), nn.ReLU())
        self.output = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, LATENT), nn.Tanh())

    def forward(self, points):
        return self.output(self.points(points).amax(dim=1))


class TextEncoder(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 128, padding_idx=0)
        self.output = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, LATENT), nn.Tanh())

    def forward(self, tokens):
        mask = (tokens != 0).unsqueeze(-1).float()
        pooled = (self.embedding(tokens) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.output(pooled)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('frequencies', 2.0 ** torch.arange(8).float() * torch.pi)
        width = LATENT + 3 + 3 * 8 * 2
        self.first = nn.Sequential(nn.Linear(width, 256), nn.Softplus(beta=10),
                                   nn.Linear(256, 256), nn.Softplus(beta=10),
                                   nn.Linear(256, 256), nn.Softplus(beta=10))
        self.second = nn.Sequential(nn.Linear(256 + width, 256), nn.Softplus(beta=10),
                                    nn.Linear(256, 256), nn.Softplus(beta=10), nn.Linear(256, 1))

    def forward(self, points, latent):
        angles = (points.unsqueeze(-1) * self.frequencies).flatten(-2)
        features = torch.cat((points, torch.sin(angles), torch.cos(angles), latent), dim=-1)
        return self.second(torch.cat((self.first(features), features), dim=-1)).squeeze(-1)


class Shape3(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.geometry = GeometryEncoder()
        self.text = TextEncoder(vocabulary_size)
        self.field = Field()
