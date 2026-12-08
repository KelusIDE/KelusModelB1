import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from .data import Dataset
from .gpu import forward_fast, limit_memory, parameters, rope_tables
from .gpu_train import mean_loss
from .model import Model, looping
from .tokenizer import PAD, BOS, USER, ASSISTANT, EOS, conversation


def generate(model, params, cos, sin, messages, maximum=144):
    tokens, _ = model.prepare_prompt(messages, reserve=maximum)
    generated = []
    stopped = 'token_limit'
    for _ in range(min(maximum, model.config.context - len(tokens))):
        logits = forward_fast(params, mx.array([tokens]), model.config, cos, sin)[0, -1]
        values = np.array(logits)
        values[[PAD, BOS, USER, ASSISTANT]] = -np.inf
        token = int(values.argmax())
        if token == EOS:
            stopped = 'eos'
            break
        tokens.append(token)
        generated.append(token)
        if looping(generated):
            stopped = 'repetition'
            break
    return model.tokenizer.decode(generated), stopped


def evaluate(checkpoint, data, out):
    limit_memory(9)
    model, header, states = Model.load(checkpoint)
    del states
    params, (cos, sin) = parameters(model), rope_tables(model)
    rows = [json.loads(line) for line in (data / 'heldout.jsonl').read_text(encoding='utf-8').splitlines()]
    groups = defaultdict(list)
    for row in rows:
        if row['split'] != 'test':
            raise ValueError('Evaluation accepts held-out test rows only')
        tokens, supervised = conversation(row['messages'], tokenizer=model.tokenizer)
        groups[row['language']].append((np.array(tokens), np.array(supervised)))
    metrics = {}
    for language, examples in sorted(groups.items()):
        dataset = object.__new__(Dataset)
        dataset.validation, dataset.last_reply_only = examples, False
        nll = mean_loss(params, model.config, cos, sin, dataset.validation_batches(1, model.config.context))
        metrics[language] = {'assistant_token_nll': nll, 'examples': len(examples)}
        print(json.dumps({'language': language, **metrics[language]}), flush=True)
    probes = json.loads((data / 'probes.json').read_text(encoding='utf-8'))
    results = []
    for row in probes:
        reply, stopped = generate(model, params, cos, sin, row['messages'])
        result = {**row, 'reply': reply, 'stopped': stopped}
        results.append(result)
        print(json.dumps({'language': row['language'], 'task': row['task'], 'reply': reply}, ensure_ascii=False), flush=True)
    report = {'checkpoint': str(checkpoint), 'steps': header.get('metadata', {}).get('steps'),
              'per_language': metrics,
              'macro_assistant_token_nll': sum(row['assistant_token_nll'] for row in metrics.values()) / len(metrics),
              'generation_settings': {'temperature': 0, 'max_new_tokens': 144}, 'probes': results,
              'fluency_verified': False, 'review': 'Read generated replies for language, relevance, correctness and paragraph coherence. NLL does not measure fluency.',
              'completed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, args.out)
