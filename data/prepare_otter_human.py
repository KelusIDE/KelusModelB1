"""Filter attributed human OASST conversations for our existing Kani tokenizer."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kelus.tokenizer import conversation, from_dict

SOURCE = 'https://huggingface.co/datasets/OpenAssistant/oasst1'


def acceptable(message):
    labels = message.get('labels', {})
    score = lambda name, default: labels.get(name, {}).get('value', default)
    return (message.get('lang') == 'en' and not message.get('deleted')
            and not message.get('synthetic') and message.get('review_result') is True
            and score('quality', 0.5) >= 0.5
            and all(score(name, 0) <= 0.1 for name in ('spam', 'pii', 'sexual_content', 'fails_task')))


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with np.load(ROOT / 'checkpoints/kani-otter-4-12-release.npz', allow_pickle=False) as z:
        header = json.loads(str(z['header']))
    tokenizer = from_dict(header['tokenizer'])
    with gzip.open(args.source, 'rt') as f:
        messages = {m['message_id']: m for m in map(json.loads, f)}
    candidates = []
    for m in messages.values():
        if m.get('role') != 'assistant' or m.get('rank') != 0 or not acceptable(m):
            continue
        chain, current = [], m
        while current:
            chain.append(current)
            current = messages.get(current.get('parent_id'))
        chain.reverse()
        if not all(acceptable(x) for x in chain) or chain[0]['role'] != 'prompter':
            continue
        turns = [{'role': 'user' if x['role'] == 'prompter' else 'assistant', 'content': x['text'].strip()} for x in chain]
        if any(len(t['content']) < 8 for t in turns) or len(turns[-1]['content']) < 40:
            continue
        ids, _ = conversation(turns, tokenizer=tokenizer)
        if len(ids) > 768:
            continue
        group = m['message_tree_id']
        split = 'validation' if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 20 == 0 else 'train'
        candidates.append({'split': split, 'family': 'oasst:' + group, 'source': SOURCE,
                           'license': 'Apache-2.0', 'source_message_ids': [x['message_id'] for x in chain], 'messages': turns})
    random.Random(28117).shuffle(candidates)
    kept, owners, seen = [], {}, set()
    for row in sorted(candidates, key=lambda r: r['split'] != 'validation'):
        keys = [(m['role'], ' '.join(m['content'].lower().split())) for m in row['messages']]
        if tuple(keys) in seen or any(owners.get(k, row['split']) != row['split'] for k in keys):
            continue
        if sum(r['split'] == row['split'] for r in kept) >= (6000 if row['split'] == 'train' else 350):
            continue
        owners.update({k: row['split'] for k in keys}); seen.add(tuple(keys)); kept.append(row)
    counts = dict(collections.Counter(r['split'] for r in kept))
    if counts.get('train', 0) < 1000 or counts.get('validation', 0) < 50:
        raise ValueError(f'Insufficient clean human examples: {counts}')
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / 'human.jsonl'
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept))
    summary = {'source': SOURCE, 'license': 'Apache-2.0', 'counts': counts,
               'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
               'data_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
               'max_tokens': 768, 'split_group': 'message tree', 'release_approved': False,
               'note': 'Human-reviewed data; automated filters do not guarantee factual accuracy.'}
    (args.out / 'human-data.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
