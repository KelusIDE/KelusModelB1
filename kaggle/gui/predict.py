"""Predict one proposed action from an image file. Does not control any applications."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

from actions import prompt, screen_action
from data import from_canvas, letterbox
from model import ComputerVision
from tokenizer import from_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--history', type=Path, help='JSON array of previous action strings')
    a = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    config = json.loads((a.model / 'config.json').read_text())
    tokenizer = from_dict(json.loads((a.model / 'tokenizer.json').read_text()))
    model = ComputerVision(config, tokenizer.vocab_size, config['classes'])
    model.load_state_dict(load_file(str(a.model / 'best.safetensors')))
    model = model.to(device).eval()
    history = json.loads(a.history.read_text()) if a.history else []
    if not isinstance(history, list) or any(not isinstance(v, str) for v in history):
        raise ValueError('History must contain previous action strings')
    ids = [257] + tokenizer.encode(prompt(a.instruction, history))
    if len(ids) + 4 >= config['max_tokens']:
        raise ValueError('Instruction exceeds context')
    image, transform = letterbox(Image.open(a.image), config['image_size'])
    pixels = torch.from_numpy(np.asarray(image, np.uint8).copy())[None].to(device)
    try:
        kind, coords, tail = model.predict(pixels, torch.tensor([ids], device=device), config['allowed_actions'])
        details = json.loads(tokenizer.decode(tail))
        if not isinstance(details, dict):
            raise ValueError('Invalid payload object')
        points = ([from_canvas(p, transform) for p in coords[:2 if kind == 'drag' else 1]]
                  if kind in ('click', 'double_click', 'right_click', 'move', 'drag', 'scroll') else [])
        action = screen_action(kind, details, points)
    except (ValueError, KeyError, IndexError):
        action = dict(action='fail', summary='The model could not produce a valid proposed action.')
    print(json.dumps(dict(proposed_action=action, executed=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
