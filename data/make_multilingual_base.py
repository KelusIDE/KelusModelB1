"""Kani multilingual base on the Mac (2026-11-09): wrap the Modal run's prepared text as a kelus.pretrain corpus.

The user tried the eight-language pilot (Otter 4.12 chat-tuned on Aya/OASST2) on the site; it answered "안녕" with
nonsense Korean, because an English-pretrained model with a 4,096-token vocabulary cannot learn a language from 28,000
chats. The real multilingual base (kaggle/kani_advanced.py on Modal: 235M parameters, 16 layers x 1024, context 1,024,
the 32,768-token tokenizer v3 from data/make_multilingual_tokenizer.py) stopped at step 10,130, 2.66B tokens, on
2026-10-27. The user said to continue it on this Mac instead of paying for Modal sessions.

Modal's last session prepared /data-multilingual/{train,validation}.bin (1.28B training tokens; the session trained
on about 0.64B of them, random windows) from FineWeb-Edu, Cosmopedia v2 and FineWeb-2 (ko, de, fr, es, pt, ja, zh),
held-out test files for validation, with test-set n-grams removed (contamination.npy). kani_advanced.py writes the
same [BOS] text [EOS] little-endian uint16 stream as kelus raw corpora, so the files are used as they are; this script
moves them into data/multilingual-base-s3/ and adds the tokenizer (from the exported weights, so they match by
construction) and a kelus-raw-corpus-v1 manifest.

    .venv/bin/python -I data/make_multilingual_base.py training-runs/kani-multilingual-base/from-modal
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kelus.corpus import digest  # noqa: E402
from kelus.model import Model  # noqa: E402


def main(source):
    source, out = Path(source), ROOT / 'data/multilingual-base-s3'
    model, header, _ = Model.load(source / 'kani-advanced.npz')
    tokenizer = model.tokenizer
    out.mkdir(exist_ok=True)
    for split in ('train', 'validation'):
        if (source / f'{split}.bin').exists():
            (source / f'{split}.bin').replace(out / f'{split}.bin')
    (out / 'tokenizer.json').write_text(json.dumps(tokenizer.to_dict()))
    tokens = {}
    for split in ('train', 'validation'):
        stream = np.memmap(out / f'{split}.bin', dtype='<u2', mode='r')
        if int(stream.max()) >= tokenizer.vocab_size:
            raise SystemExit(f'{split}.bin has token ids past the vocabulary ({int(stream.max())} >= {tokenizer.vocab_size})')
        tokens[split] = len(stream)
    modal = json.loads((source / 'manifest.json').read_text())
    if modal['train_tokens'] != tokens['train'] or modal['validation_tokens'] != tokens['validation']:
        raise SystemExit(f'token counts differ from the Modal manifest: {tokens}')
    manifest = {'format': 'kelus-raw-corpus-v1', 'dtype': '<u2', 'vocabulary': tokenizer.vocab_size,
                'tokenizer_sha256': digest(out / 'tokenizer.json'), 'tokens': tokens,
                'files': {split: digest(out / f'{split}.bin') for split in tokens},
                'source': 'kaggle/kani_advanced.py prepare, Modal volume kani-advanced /data-multilingual (multilingual session 3)',
                'source_key': modal['key'],
                'tokenizer_source': 'tokenizer stored in the exported multilingual weights (kaggle/kani_tokenizer_multilingual.json)',
                'packing': 'BOS/document/EOS concatenation within each split. Random contiguous windows, all next-token positions supervised.',
                'note': 'The parent run trained on about half of these windows (0.64B of 1.28B tokens) in its last session.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    stream = np.memmap(out / 'train.bin', dtype='<u2', mode='r')
    rng = np.random.default_rng(7)
    for start in rng.integers(0, len(stream) - 200, size=6):
        print(repr(tokenizer.decode([int(t) for t in stream[start:start + 40] if not 256 <= t <= 260])[:120]))
    print(json.dumps({'out': str(out), 'tokens': tokens, 'vocabulary': tokenizer.vocab_size, 'config': str(model.config)}))


if __name__ == '__main__':
    main(sys.argv[1])
