"""Kani Aspectus for the site and the CLI: <out>/b1.json + <out>/b1.bin (format 'kelus-aspectus-web' v1; the file names
of the chat models, so the site's download cache and the model host serve it unchanged) from a safetensors file with
kelus/aspectus.py names and its run folder's config.json + classes.json.

Layout (read by site/aspectus.js):
- linear weights [out, in] become int8 [in, out] with one float32 scale per output, the layout of the site's
  WebAssembly kernels (site/kernels/build.mjs); convolutions [out, 3, 3, in] become int8 [9 * in, out], 3 x 3 patches
  in (row, column, channel) order;
- the token table [vocab, width] becomes int8 with one scale per row (looked up for the input, dotted for the scores);
- norms, biases, positions, the style table and the small label head stay float32 (all float32 with --float32).

    .venv/bin/python -m kelus.export_aspectus --model training-runs/aspectus-kaggle/s2/aspectus/best.safetensors --out site/models/aspectus-1
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

TOKENIZER = Path('data/big-v1/tokenizer.json')

FLOAT_ONLY = ('picture_position', 'token_position', 'style.weight', 'label_head.weight')


def read_safetensors(path):
    data = Path(path).read_bytes()
    size = struct.unpack('<Q', data[:8])[0]
    header = json.loads(data[8:8 + size])
    out = {}
    for name, info in header.items():
        if name == '__metadata__':
            continue
        if info['dtype'] != 'F32':
            raise ValueError(f'{name}: only float32 weights are supported, not {info["dtype"]}')
        start, end = info['data_offsets']
        out[name] = np.frombuffer(data, '<f4', (end - start) // 4, 8 + size + start).reshape(info['shape'])
    return out


def quantize(matrix, axis):
    """int8 values and float32 scales, one scale per slice along `axis` (absolute maximum maps to 127)."""
    scale = np.abs(matrix).max(axis=axis) / 127.0
    scale[scale == 0] = 1.0
    values = np.clip(np.rint(matrix / np.expand_dims(scale, axis)), -127, 127).astype(np.int8)
    return values, scale.astype('<f4')


def export(model_path, out, name='Kani Aspectus', int8=True):
    model_path = Path(model_path)
    run = model_path.parent
    config = json.loads((run / 'config.json').read_text())
    classes = json.loads((run / 'classes.json').read_text())
    tokenizer_path = run / 'tokenizer.json'
    tokenizer = json.loads((tokenizer_path if tokenizer_path.exists() else TOKENIZER).read_text())
    weights = read_safetensors(model_path)
    if any(not np.isfinite(value).all() for value in weights.values()):
        raise ValueError('Cannot export nonfinite Aspectus weights')
    tensors, chunks, offset, quantized = [], [], 0, []
    for key in sorted(weights):
        value = np.asarray(weights[key], '<f4')
        layout = None
        if value.ndim == 4:  # convolution [out, 3, 3, in] -> [9 * in, out]
            value, layout = value.reshape(value.shape[0], -1).T, 'patches'
        elif value.ndim == 2 and key.endswith('.weight') and key not in FLOAT_ONLY and key != 'token.weight':
            value, layout = value.T, 'inputs_outputs'  # linear [out, in] -> [in, out]
        elif key == 'token.weight':
            layout = 'rows'
        value = np.ascontiguousarray(value, '<f4')
        if int8 and layout:
            axis = 1 if layout == 'rows' else 0
            values, scale = quantize(value, axis)
            quantized.append((key, list(value.shape), values, axis, offset, layout))
            value, key = scale, key + '.scale'
        tensors.append({'name': key, 'shape': list(value.shape), 'offset': offset, **({'layout': layout} if layout else {})})
        chunks.append(value.tobytes())
        offset += value.size
    position = offset * 4
    for key, shape, values, axis, scale_offset, layout in quantized:
        tensors.append({'name': key, 'shape': shape, 'dtype': 'int8', 'byte_offset': position, 'scale': scale_offset,
                        'scale_axis': axis, 'layout': layout})
        chunks.append(values.tobytes())
        position += values.size
    chunks.append(b'\0' * (-position % 4))
    data = b''.join(chunks)
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    keep = ('image_size', 'width', 'heads', 'encoder_layers', 'decoder_layers', 'max_tokens', 'styles', 'question_format')
    manifest = {
        'format': 'kelus-aspectus-web', 'version': 1, 'name': name, 'specialist': 'pictures',
        'config': {k: config[k] for k in keep if k in config}, 'tokenizer': tokenizer,
        'labels': classes['names'], 'tensors': tensors,
        'parameters': int(sum(int(np.prod(w.shape)) for w in weights.values())),
        'quantization': 'int8-per-channel' if int8 else None,
        'weights_sha256': hashlib.sha256(data).hexdigest(),
        'source_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    manifest['bytes'] = len(data)
    (destination / 'b1.bin').write_bytes(data)
    (destination / 'b1.json').write_text(json.dumps(manifest, ensure_ascii=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, help='best.safetensors next to config.json and classes.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--name', default='Kani Aspectus')
    parser.add_argument('--float32', action='store_true', help='keep every weight float32 (exact checks)')
    args = parser.parse_args()
    manifest = export(args.model, args.out, args.name, int8=not args.float32)
    print(json.dumps({k: manifest[k] for k in ('name', 'parameters', 'config', 'quantization', 'weights_sha256')}))


if __name__ == '__main__':
    main()
