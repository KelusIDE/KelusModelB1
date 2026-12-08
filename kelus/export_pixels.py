import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class Graph:
    def __init__(self, weights):
        self.weights = weights
        self.nodes, self.initializers, self.used = [], [], set()

    def constant(self, value, name=None):
        name = name or f'constant_{len(self.initializers)}'
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def weight(self, name):
        if name not in self.used:
            self.constant(self.weights[name], name)
            self.used.add(name)
        return name

    def op(self, kind, *inputs, **attrs):
        name = f'{kind}_{len(self.nodes)}'
        self.nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def scalar(self, value):
        return self.constant(np.float32(value))

    def reshape(self, x, shape):
        return self.op('Reshape', x, self.constant(np.array(shape, dtype=np.int64)))

    def silu(self, x):
        return self.op('Mul', x, self.op('Sigmoid', x))

    def linear(self, x, prefix):
        return self.op('Gemm', x, self.weight(prefix + '.weight'), self.weight(prefix + '.bias'), transB=1)

    def conv(self, x, prefix, stride=1):
        k = self.weights[prefix + '.weight'].shape[-1]
        return self.op('Conv', x, self.weight(prefix + '.weight'), self.weight(prefix + '.bias'),
                       kernel_shape=[k, k], strides=[stride, stride], pads=[k // 2] * 4)

    def norm(self, x, prefix, channels, res):
        grouped = self.reshape(x, [2, 32, -1])
        normalized = self.op('InstanceNormalization', grouped,
                             self.constant(np.ones(32, np.float32)), self.constant(np.zeros(32, np.float32)), epsilon=1e-5)
        restored = self.reshape(normalized, [2, channels, res, res])
        gain = self.reshape(self.weight(prefix + '.weight'), [1, channels, 1, 1])
        bias = self.reshape(self.weight(prefix + '.bias'), [1, channels, 1, 1])
        return self.op('Add', self.op('Mul', restored, gain), bias)

    def attention(self, x, prefix, channels, res):
        heads = max(1, channels // 64)
        qkv = self.conv(self.norm(x, prefix + '.norm', channels, res), prefix + '.qkv')
        qkv = self.reshape(qkv, [2, 3, heads, channels // heads, res * res])
        parts = [self.op('Gather', qkv, self.constant(np.int64(i)), axis=1) for i in range(3)]
        q, k, v = [self.op('Transpose', p, perm=[0, 1, 3, 2]) for p in parts]
        logits = self.op('Mul', self.op('MatMul', q, self.op('Transpose', k, perm=[0, 1, 3, 2])), self.scalar((channels // heads) ** -0.5))
        out = self.op('MatMul', self.op('Softmax', logits, axis=-1), v)
        out = self.reshape(self.op('Transpose', out, perm=[0, 1, 3, 2]), [2, channels, res, res])
        return self.op('Mul', self.op('Add', x, self.conv(out, prefix + '.out')), self.scalar(math.sqrt(0.5)))

    def block(self, x, e, prefix, cin, cout, res):
        h = self.conv(self.silu(self.norm(x, prefix + '.norm1', cin, res)), prefix + '.conv1')
        condition = self.reshape(self.linear(e, prefix + '.emb'), [2, 2, cout, 1, 1])
        scale, shift = [self.op('Gather', condition, self.constant(np.int64(i)), axis=1) for i in range(2)]
        h = self.op('Add', self.op('Mul', self.norm(h, prefix + '.norm2', cout, res), self.op('Add', scale, self.scalar(1))), shift)
        h = self.conv(self.silu(h), prefix + '.conv2')
        skip = self.conv(x, prefix + '.skip') if cin != cout else x
        out = self.op('Mul', self.op('Add', skip, h), self.scalar(math.sqrt(0.5)))
        if prefix + '.attention.qkv.weight' in self.weights:
            out = self.attention(out, prefix + '.attention', cout, res)
        return out


def export(checkpoint, destination):
    config = json.loads(checkpoint.with_suffix('.json').read_text())
    if config['subjects'] != ['anime face']:
        raise ValueError('This export targets the trained, single-subject anime-face checkpoint.')
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(checkpoint, allow_pickle=False) as weights:
        g = Graph(weights)
        phase = g.op('Mul', 'noise', g.constant(weights['fourier.freqs'][None] * np.float32(2 * math.pi)))
        g.used.add('fourier.freqs')
        fourier = g.op('Concat', g.op('Cos', phase), g.op('Sin', phase), axis=1)
        noise = g.linear(g.silu(g.linear(fourier, 'noise.0')), 'noise.2')
        labels = g.op('Gather', g.weight('label.weight'), g.constant(np.array([0, 1], np.int64)), axis=0)
        e = g.silu(g.op('Add', noise, labels))
        size, channels = config['size'], config['channels']
        h = g.conv('image', 'inp')
        skips, ch, res, layer = [(h, channels)], channels, size, 0
        for level, mult in enumerate(config['mults']):
            for _ in range(config['blocks']):
                h = g.block(h, e, f'down.{layer}', ch, channels * mult, res)
                ch = channels * mult
                skips.append((h, ch))
                layer += 1
            if level < len(config['mults']) - 1:
                h = g.conv(h, f'down.{layer}.conv', stride=2)
                skips.append((h, ch))
                res //= 2
                layer += 1
        for i in range(2):
            h = g.block(h, e, f'mid.{i}', ch, ch, res)
        layer = 0
        for level, mult in reversed(list(enumerate(config['mults']))):
            for _ in range(config['blocks'] + 1):
                skip, skip_ch = skips.pop()
                h = g.block(g.op('Concat', h, skip, axis=1), e, f'up.{layer}', ch + skip_ch, channels * mult, res)
                ch = channels * mult
                layer += 1
            if level > 0:
                h = g.op('Resize', h, '', g.constant(np.array([1, 1, 2, 2], np.float32)), mode='nearest', coordinate_transformation_mode='asymmetric', nearest_mode='floor')
                h = g.conv(h, f'up.{layer}.conv')
                res *= 2
                layer += 1
        out = g.conv(g.silu(g.norm(h, 'out_norm', ch, res)), 'out')
        g.nodes.append(helper.make_node('Identity', [out], ['prediction']))
        if set(weights.files) != g.used:
            raise ValueError(f'Unused checkpoint weights: {set(weights.files) - g.used}')
        graph = helper.make_graph(g.nodes, 'Kani Pixels v3', [
            helper.make_tensor_value_info('image', TensorProto.FLOAT, [2, 3, size, size]),
            helper.make_tensor_value_info('noise', TensorProto.FLOAT, [2, 1]),
        ], [helper.make_tensor_value_info('prediction', TensorProto.FLOAT, [2, 3, size, size])], g.initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
        onnx.checker.check_model(model)
        with TemporaryDirectory(dir=destination) as temporary:
            temporary = Path(temporary)
            onnx.save_model(model, temporary / 'denoiser.onnx', save_as_external_data=True,
                            all_tensors_to_one_file=True, location='denoiser.data', size_threshold=1024)
            for name in ('denoiser.data', 'denoiser.onnx'):
                (temporary / name).replace(destination / name)
    payload = destination / 'denoiser.data'
    with payload.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = {**config, 'kind': 'edm-unet', 'weights_sha256': digest, 'weights_bytes': payload.stat().st_size,
                'sigma_min': 0.002, 'sigma_max': 80, 'rho': 7, 'trained_from_scratch': True,
                'scope': 'Anime face portraits only. No text encoder; prompts cannot control details.'}
    (destination / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'directory': str(destination), 'weights_bytes': payload.stat().st_size, 'sha256': digest}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/kani-pixels-v3/kani-pixels-v3.npz'))
    parser.add_argument('--out', type=Path, default=Path('site/models/pixels-v3'))
    args = parser.parse_args()
    export(args.checkpoint, args.out)
