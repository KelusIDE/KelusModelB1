"""COCO CIDEr-D of a Kani Aspectus checkpoint on the Mac (MLX on the CPU, so a GPU trainer can keep running): the first
512 COCO validation pictures by id that have short captions (the trainer's coco_cider set), greedy 'short' style
descriptions, scored with aspectus_tpu.cider_d (matches pycocoevalcap). The COCO test half is never read here.

    .venv/bin/python kaggle/aspectus/score_coco.py --model training-runs/aspectus-kaggle/s2/aspectus/best.safetensors \
        --coco ~/Downloads/kaggle-reports/aspectus-coco/aspectus-data/coco
"""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent.parent / 'kelus'))  # tokenizer.py, as on Kaggle
sys.path.insert(0, str(HERE))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from aspectus_tpu import cider_d, picture  # noqa: E402
from kelus.aspectus import BOS, EOS, PAD, describe, load_model  # noqa: E402


def banned(seq, no_repeat=4):
    """Tokens that would repeat a token n-gram already in seq."""
    if len(seq) < no_repeat:
        return []
    prefix = tuple(seq[-(no_repeat - 1):])
    return [seq[j + no_repeat - 1] for j in range(len(seq) - no_repeat + 1) if tuple(seq[j:j + no_repeat - 1]) == prefix]


def beam_describe(model, pixels, config, style, beam=3, alpha=1.0):
    """Beam search: the k best partial descriptions per picture by summed log probability; a finished one scores
    sum / length**alpha. No repeated 4-gram, PAD/BOS banned, as in greedy describe()."""
    count = len(pixels)
    picture = mx.repeat(model.encode(mx.array(pixels)), beam, axis=0)
    styles = mx.array([config['styles'].index(style)] * count * beam) if config.get('styles') else None
    seqs = [[[BOS] for _ in range(beam)] for _ in range(count)]
    scores = np.full((count, beam), -np.inf)
    scores[:, 0] = 0.0
    finished = [[] for _ in range(count)]
    done = [False] * count
    for _ in range(config['max_tokens']):
        tokens = mx.array(np.array([s for group in seqs for s in group], np.int32))
        logits = model.decode(tokens, picture, styles)[:, -1, :].astype(mx.float32)
        logp = np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True)).reshape(count, beam, -1)
        logp[:, :, [PAD, BOS]] = -np.inf
        for i in range(count):
            if done[i]:  # keep every row the same length
                seqs[i] = [seq + [PAD] for seq in seqs[i]]
                continue
            for b in range(beam):
                for t in banned(seqs[i][b]):
                    logp[i, b, t] = -np.inf
            total = (scores[i][:, None] + logp[i]).reshape(-1)
            order = np.argsort(-total)[:2 * beam]
            new_seqs, new_scores = [], []
            for flat in order:
                if not np.isfinite(total[flat]):
                    break
                b, t = divmod(int(flat), logp.shape[2])
                seq = seqs[i][b] + [t]
                if t == EOS:
                    finished[i].append((total[flat] / max(1, len(seq) - 2) ** alpha, seq))
                elif len(new_seqs) < beam:
                    new_seqs.append(seq)
                    new_scores.append(total[flat])
            best_live = max(new_scores) / max(1, len(new_seqs[0]) - 1) ** alpha if new_seqs else -np.inf
            if len(finished[i]) >= beam and max(f[0] for f in finished[i]) >= best_live or not new_seqs:
                done[i] = True
            while len(new_seqs) < beam:  # keep the shape; dead rows never win
                new_seqs.append(seqs[i][0] + [PAD])
                new_scores.append(-np.inf)
            seqs[i], scores[i] = new_seqs, np.array(new_scores)
        if all(done):
            break
    out = []
    for i in range(count):
        pool = finished[i] or [(scores[i][0], seqs[i][0])]
        seq = max(pool, key=lambda f: f[0])[1]
        out.append([t for t in seq[1:] if t not in (PAD, EOS)])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--coco', required=True, help='folder with index.jsonl and the shard holding the validation rows')
    parser.add_argument('--pictures', type=int, default=512)
    parser.add_argument('--style', default='short')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--beam', type=int, default=1)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--out', help='write every description here (jsonl)')
    args = parser.parse_args()
    mx.set_default_device(mx.cpu)
    model, config, _classes, tokenizer = load_model(args.model)
    folder = Path(args.coco).expanduser()
    rows = [json.loads(line) for line in (folder / 'index.jsonl').open()]
    rows = sorted((r for r in rows if r['split'] == 'validation' and r['captions'].get('short')), key=lambda r: r['id'])[:args.pictures]
    started, said = time.time(), []
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i + args.batch]
        pixels = []
        for r in batch:
            with open(folder / r['shard'], 'rb') as f:
                f.seek(r['offset'])
                pixels.append(picture(f.read(r['length']), config['image_size']))
        found = (beam_describe(model, np.stack(pixels), config, args.style, args.beam, args.alpha) if args.beam > 1
                 else describe(model, np.stack(pixels), config, style=args.style))
        said += [tokenizer.decode(ids) for ids in found]
    score, _each = cider_d(said, [r['captions']['short'] for r in rows])
    if args.out:
        with open(args.out, 'w') as f:
            for r, text in zip(rows, said):
                f.write(json.dumps({'id': r['id'], 'said': text, 'references': r['captions']['short']}) + '\n')
    print(json.dumps({'model': args.model, 'pictures': len(rows), 'style': args.style, 'beam': args.beam, 'alpha': args.alpha, 'cider_d': round(score * 100, 1),
                      'seconds': round(time.time() - started), 'examples': said[:3]}))


if __name__ == '__main__':
    main()
