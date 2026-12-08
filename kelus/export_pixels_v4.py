"""Kani Pixels v4 (kaggle/pixels_broad/pixels_tpu.py) -> ONNX for the site's WebGPU image worker.

The graph is the caption-conditioned U-Net: Kani Pixels v3's layers plus the caption layers (text_norm,
text_projection, text_cross.*). The caption reader itself (the first 16 blocks of Kani Otter 4.13) is not in the
graph: the browser runs it with site/b1.js on the Otter 4.13 weights the chat already downloads, and passes its
states in.

Inputs (batch 2: the caption row and the empty-caption row used for guidance)
  image  [2, 3, 64, 64]  noisy picture already scaled by c_in = 1 / sqrt(sigma^2 + 0.25)
  noise  [2, 1]          log(sigma) / 4
  states [2, T, 1024]    Otter 4.13 residual stream after block 16 for BOS caption EOS (rows padded with zeros)
  keep   [2, T]          1 for real tokens, 0 for padding
Output
  prediction [2, 3, 64, 64]  the U-Net output F; the denoised picture is c_skip * x + c_out * F

Weights are stored as float16 and cast to float32 inside the graph (half the download; the cast is folded when
the session loads).

    python -I kelus/export_pixels_v4.py --checkpoint path/kani-pixels-broad-v4.npz --config path/config.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_pixels import Graph  # noqa: E402

TEXT_LAYERS = 16


class HalfGraph(Graph):
    """Graph whose checkpoint weights are float16 initializers followed by a Cast to float32."""

    def weight(self, name):
        cast = name + '.f32'
        if name not in self.used:
            self.constant(np.asarray(self.weights[name], np.float16), name)
            self.nodes.append(helper.make_node('Cast', [name], [cast], name='Cast_' + name, to=TensorProto.FLOAT))
            self.used.add(name)
        return cast

    # Shapes come from the input, so one graph draws square (64 x 64) and wide (64 x 112) pictures.
    def norm(self, x, prefix, channels, res):
        grouped = self.reshape(x, [2, 32, -1])
        normalized = self.op('InstanceNormalization', grouped,
                             self.constant(np.ones(32, np.float32)), self.constant(np.zeros(32, np.float32)), epsilon=1e-5)
        restored = self.op('Reshape', normalized, self.op('Shape', x))
        gain = self.reshape(self.weight(prefix + '.weight'), [1, channels, 1, 1])
        bias = self.reshape(self.weight(prefix + '.bias'), [1, channels, 1, 1])
        return self.op('Add', self.op('Mul', restored, gain), bias)

    def attention(self, x, prefix, channels, res):
        heads = max(1, channels // 64)
        qkv = self.conv(self.norm(x, prefix + '.norm', channels, res), prefix + '.qkv')
        qkv = self.reshape(qkv, [2, 3, heads, channels // heads, -1])
        parts = [self.op('Gather', qkv, self.constant(np.int64(i)), axis=1) for i in range(3)]
        q, k, v = [self.op('Transpose', p, perm=[0, 1, 3, 2]) for p in parts]
        logits = self.op('Mul', self.op('MatMul', q, self.op('Transpose', k, perm=[0, 1, 3, 2])), self.scalar((channels // heads) ** -0.5))
        out = self.op('MatMul', self.op('Softmax', logits, axis=-1), v)
        out = self.op('Reshape', self.op('Transpose', out, perm=[0, 1, 3, 2]), self.op('Shape', x))
        return self.op('Mul', self.op('Add', x, self.conv(out, prefix + '.out')), self.scalar(math.sqrt(0.5)))

    def cross(self, x, words, bias, prefix, channels, res):
        """x + out(softmax(q(x) k(words)^T / sqrt(d) + bias) v(words)), as pixels_tpu.cross_attention."""
        heads = max(1, channels // 64)
        width = channels // heads
        q = self.conv(self.norm(x, prefix + '.norm', channels, res), prefix + '.q')
        q = self.op('Transpose', self.reshape(q, [2, heads, width, -1]), perm=[0, 1, 3, 2])  # [2, n, HW, d]
        kv = self.op('Add', self.op('MatMul', words, self.op('Transpose', self.weight(prefix + '.kv.weight'), perm=[1, 0])),
                     self.weight(prefix + '.kv.bias'))  # [2, T, 2c]
        kv = self.reshape(kv, [2, -1, 2, heads, width])
        k, v = [self.op('Transpose', self.op('Gather', kv, self.constant(np.int64(i)), axis=2), perm=[0, 2, 1, 3])
                for i in range(2)]  # [2, n, T, d]
        logits = self.op('Mul', self.op('MatMul', q, self.op('Transpose', k, perm=[0, 1, 3, 2])), self.scalar(width ** -0.5))
        out = self.op('MatMul', self.op('Softmax', self.op('Add', logits, bias), axis=-1), v)  # [2, n, HW, d]
        out = self.op('Reshape', self.op('Transpose', out, perm=[0, 1, 3, 2]), self.op('Shape', x))
        return self.op('Add', x, self.conv(out, prefix + '.out'))


def build(weights, config):
    g = HalfGraph(weights)
    # caption: layer norm, mean over real tokens -> projection (added to the noise embedding)
    words = g.op('LayerNormalization', 'states', g.weight('text_norm.weight'), g.weight('text_norm.bias'), axis=-1, epsilon=1e-5)
    mask = g.op('Unsqueeze', 'keep', g.constant(np.array([2], np.int64)))
    total = g.op('ReduceSum', g.op('Mul', words, mask), g.constant(np.array([1], np.int64)), keepdims=0)
    count = g.op('Max', g.op('ReduceSum', 'keep', g.constant(np.array([1], np.int64)), keepdims=1), g.scalar(1.0))
    cond = g.linear(g.op('Div', total, count), 'text_projection')
    bias = g.reshape(g.op('Mul', g.op('Sub', 'keep', g.scalar(1.0)), g.scalar(1e9)), [2, 1, 1, -1])

    phase = g.op('Mul', 'noise', g.constant(np.asarray(weights['fourier.freqs'], np.float32)[None] * np.float32(2 * math.pi)))
    g.used.add('fourier.freqs')
    fourier = g.op('Concat', g.op('Cos', phase), g.op('Sin', phase), axis=1)
    noise = g.linear(g.silu(g.linear(fourier, 'noise.0')), 'noise.2')
    e = g.silu(g.op('Add', g.op('Add', noise, g.weight('label.weight')), cond))

    def run(h, part, layer, cin, cout, res):
        h = g.block(h, e, f'{part}.{layer}', cin, cout, res)
        name = f'text_cross.{part}{layer}'
        return g.cross(h, words, bias, name, cout, res) if name + '.q.weight' in weights else h

    size, channels = config['size'], config['channels']
    h = g.conv('image', 'inp')
    skips, ch, res, layer = [(h, channels)], channels, size, 0
    for level, mult in enumerate(config['mults']):
        for _ in range(config['blocks']):
            h = run(h, 'down', layer, ch, channels * mult, res)
            ch = channels * mult
            skips.append((h, ch))
            layer += 1
        if level < len(config['mults']) - 1:
            h = g.conv(h, f'down.{layer}.conv', stride=2)
            skips.append((h, ch))
            res //= 2
            layer += 1
    for i in range(2):
        h = run(h, 'mid', i, ch, ch, res)
    layer = 0
    for level, mult in reversed(list(enumerate(config['mults']))):
        for _ in range(config['blocks'] + 1):
            skip, skip_ch = skips.pop()
            h = run(g.op('Concat', h, skip, axis=1), 'up', layer, ch + skip_ch, channels * mult, res)
            ch = channels * mult
            layer += 1
        if level > 0:
            h = g.op('Resize', h, '', g.constant(np.array([1, 1, 2, 2], np.float32)), mode='nearest',
                     coordinate_transformation_mode='asymmetric', nearest_mode='floor')
            h = g.conv(h, f'up.{layer}.conv')
            res *= 2
            layer += 1
    out = g.conv(g.silu(g.norm(h, 'out_norm', ch, res)), 'out')
    g.nodes.append(helper.make_node('Identity', [out], ['prediction']))
    unused = set(weights) - g.used
    if unused:
        raise ValueError(f'Unused checkpoint weights: {sorted(unused)[:8]}')
    width = weights['text_norm.weight'].shape[0]
    graph = helper.make_graph(g.nodes, 'Kani Pixels v4', [
        helper.make_tensor_value_info('image', TensorProto.FLOAT, [2, 3, 'height', 'width']),
        helper.make_tensor_value_info('noise', TensorProto.FLOAT, [2, 1]),
        helper.make_tensor_value_info('states', TensorProto.FLOAT, [2, 'tokens', width]),
        helper.make_tensor_value_info('keep', TensorProto.FLOAT, [2, 'tokens']),
    ], [helper.make_tensor_value_info('prediction', TensorProto.FLOAT, [2, 3, 'height', 'width'])], g.initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def load(checkpoint):
    with np.load(checkpoint, allow_pickle=False) as z:
        weights = {k: z[k] for k in z.files}
    if any(not np.isfinite(v).all() for v in weights.values()):
        raise ValueError('Checkpoint contains nonfinite weights')
    return weights


def export(checkpoint, config_path, destination, extra):
    config = json.loads(Path(config_path).read_text())
    if config.get('text_layers') != TEXT_LAYERS or config.get('size') != 64:
        raise ValueError(f'Unexpected Pixels v4 settings: {config}')
    weights = load(checkpoint)
    model = build(weights, config)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temporary:
        temporary = Path(temporary)
        onnx.save_model(model, temporary / 'denoiser.onnx', save_as_external_data=True,
                        all_tensors_to_one_file=True, location='denoiser.data', size_threshold=1024)
        for name in ('denoiser.data', 'denoiser.onnx'):
            (temporary / name).replace(destination / name)
    payload = destination / 'denoiser.data'
    with payload.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    parameters = int(sum(v.size for k, v in weights.items() if k not in ('fourier.freqs', 'label.weight')))
    manifest = {
        'model': 'Kani Pixels v4', 'kind': 'edm-unet-text', 'size': config['size'], 'channels': config['channels'],
        'mults': config['mults'], 'blocks': config['blocks'], 'attention': config['attention'],
        'parameters': parameters, 'sigma_data': 0.5, 'sigma_min': 0.002, 'sigma_max': 80, 'rho': 7,
        'sample_steps': config['sample_steps'], 'guidance': config['guidance'],
        'text_encoder': {'model': 'otter-4-13', 'source_checkpoint_sha256': config['otter_sha256'],
                         'layers': TEXT_LAYERS, 'width': int(weights['text_norm.weight'].shape[0]),
                         'max_tokens': config['max_tokens']},
        'weights_sha256': digest, 'weights_bytes': payload.stat().st_size, 'weights_dtype': 'float16',
        **extra,
    }
    (destination / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'directory': str(destination), 'weights_bytes': payload.stat().st_size, 'sha256': digest,
                      'parameters': parameters}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--progress', type=Path, help='progress.json of the run (steps and pictures seen go in model.json)')
    parser.add_argument('--out', type=Path, default=Path('site/models/pixels-v4'))
    args = parser.parse_args()
    extra = {}
    if args.progress:
        progress = json.loads(args.progress.read_text())
        extra = {'steps': progress['step'], 'pictures_seen': progress['pictures_seen']}
    export(args.checkpoint, args.config, args.out, extra)
