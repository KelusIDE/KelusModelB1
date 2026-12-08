"""Raw-text continuations from a base (not chat-tuned) checkpoint, the way kaggle/kani_advanced.py writes samples.json.

Same decoding as kani_advanced.generate (60 tokens, temperature 0.8, top-k 40, seed 0) on the Mac's GPU, so a Mac
continuation of a Kaggle/Modal run can be compared prompt by prompt. Prompts default to the keys of a samples.json.

    .venv/bin/python -m kelus.raw_samples --checkpoint training-runs/kani-multilingual-base/latest.npz \
        --prompts training-runs/kani-multilingual-base/from-modal/samples.json --out training-runs/kani-multilingual-base/samples-latest.json
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .gpu import forward_fast, limit_memory, parameters, rope_tables
from .model import Model
from .tokenizer import BOS, EOS, PAD, USER, ASSISTANT


def continuation(model, params, cos, sin, prompt, tokens=60, temperature=0.8, top_k=40, seed=0):
    rng = np.random.default_rng(seed)
    ids = [BOS] + model.tokenizer.encode(prompt)
    out = []
    for _ in range(tokens):
        logits = np.array(forward_fast(params, mx.array([ids[-model.config.context:]]), model.config, cos, sin)[0, -1], dtype=np.float64)
        logits[[PAD, BOS, USER, ASSISTANT]] = -np.inf
        top = np.argpartition(logits, -top_k)[-top_k:]
        weights = np.exp((logits[top] - logits[top].max()) / temperature)
        token = int(top[rng.choice(top_k, p=weights / weights.sum())])
        if token == EOS:
            break
        ids.append(token)
        out.append(token)
    return prompt + model.tokenizer.decode(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--prompts', required=True, help='a samples.json (its keys) or a JSON list of prompts')
    parser.add_argument('--out', required=True)
    parser.add_argument('--memory-gb', type=float, default=6)
    args = parser.parse_args()
    limit_memory(args.memory_gb)
    prompts = json.loads(Path(args.prompts).read_text(encoding='utf-8'))
    prompts = list(prompts) if isinstance(prompts, (dict, list)) else []
    model, _, states = Model.load(args.checkpoint)
    del states
    params, (cos, sin) = parameters(model), rope_tables(model)
    samples = {prompt: continuation(model, params, cos, sin, prompt) for prompt in prompts}
    Path(args.out).write_text(json.dumps(samples, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for text in samples.values():
        print(text.replace('\n', ' ')[:160], flush=True)


if __name__ == '__main__':
    main()
