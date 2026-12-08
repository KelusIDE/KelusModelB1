"""Kani Pixels upscalers (kaggle/pixels_sr/train_sr.py EMA weights) -> ONNX for the site's WebGPU picture worker.

  sr1.onnx  inputs image [1,3,H,W] (noisy picture times c_in), noise [1,1] (log(sigma)/4), low [1,3,H,W] (the
            low-resolution picture enlarged 4x with bicubic, plus AUG_USE noise), aug [1] -> prediction [1,3,H,W]
  sr2.onnx  input low [1,3,h,w] in [-1, 1] -> high [1,3,4h,4w]
H, W and h, w are free (multiples of 8 for sr1). Weights are stored as float16 and cast to float32 in the graph.

    python -I kelus/export_pixels_sr.py --sr1 run/sr1/ema.pt --sr2 run/sr2/ema.pt --out site/models/pixels-sr-1
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'kaggle' / 'pixels_sr'))
import train_sr as T  # noqa: E402


class EightChannels(torch.nn.Module):
    """sr1's first conv takes 6 channels (noisy picture + enlarged low); onnxruntime-web's WebGPU Conv gives wrong results for
    6 input channels, so the export pads the input with 2 zero channels and the weight with zeros (same output)."""

    def __init__(self, conv):
        super().__init__()
        self.conv = torch.nn.Conv2d(8, conv.out_channels, conv.kernel_size, padding=conv.padding)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :conv.in_channels] = conv.weight
            self.conv.bias.copy_(conv.bias)

    def forward(self, x):
        return self.conv(torch.cat([x, x[:, :2] * 0], 1))


class SR1(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        if net.inp.in_channels == 6:
            net.inp = EightChannels(net.inp)
        self.net = net

    def forward(self, image, noise, low, aug):
        return self.net(image, noise[:, 0], low, aug)


def half_weights(model):
    """Float32 initializers (bigger than 1 KiB) -> float16 initializer + Cast node."""
    graph = model.graph
    casts = []
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) * 4 <= 1024:
            continue
        array = numpy_helper.to_array(init)
        name = init.name
        half = numpy_helper.from_array(array.astype(np.float16), name + '.f16')
        graph.initializer.remove(init)
        graph.initializer.append(half)
        casts.append(helper.make_node('Cast', [name + '.f16'], [name], name='Cast_' + name, to=TensorProto.FLOAT))
    for node in reversed(casts):
        graph.node.insert(0, node)
    return model


def export_one(module, inputs, names, outputs, dynamic, path):
    module.eval()
    temporary = path.with_suffix('.tmp.onnx')
    torch.onnx.export(module, inputs, str(temporary), input_names=names, output_names=outputs, dynamic_axes=dynamic,
                      opset_version=17, do_constant_folding=True, dynamo=False)
    model = half_weights(onnx.load(str(temporary)))
    temporary.unlink()
    onnx.checker.check_model(model)
    data = path.with_suffix('.data')
    data.unlink(missing_ok=True)  # onnx appends external data to an existing file
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location=data.name, size_threshold=1024)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    return {'graph': path.name, 'weights': data.name, 'weights_sha256': digest, 'weights_bytes': data.stat().st_size}


def load(path, make):
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = json.loads((Path(path).parent / 'config.json').read_text())
    net = make(config)
    net.load_state_dict(state)
    net.eval()
    return net, config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sr1', type=Path, required=True)
    p.add_argument('--sr2', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sr1, c1 = load(args.sr1, lambda c: T.SRUNet(c['channels']))
    sr2, c2 = load(args.sr2, lambda c: T.Upscaler(c['channels'], c['blocks']))
    x = torch.randn(1, 3, 64, 96)
    one = export_one(SR1(sr1), (x, torch.zeros(1, 1), x, torch.zeros(1)), ['image', 'noise', 'low', 'aug'], ['prediction'],
                     {'image': {2: 'height', 3: 'width'}, 'low': {2: 'height', 3: 'width'}, 'prediction': {2: 'height', 3: 'width'}},
                     args.out / 'sr1.onnx')
    two = export_one(sr2, (torch.randn(1, 3, 16, 24),), ['low'], ['high'],
                     {'low': {2: 'height', 3: 'width'}, 'high': {2: 'out_height', 3: 'out_width'}}, args.out / 'sr2.onnx')
    progress1 = json.loads((args.sr1.parent / 'progress.json').read_text())
    progress2 = json.loads((args.sr2.parent / 'progress.json').read_text())
    manifest = {
        'model': 'Kani Pixels Upscalers 1', 'kind': 'pixels-sr',
        'sr1': {**one, 'scale': 4, 'parameters': c1['parameters'], 'steps': progress1['step'], 'pictures_seen': progress1['seen'],
                'sigma_data': T.SIGMA_DATA, 'sigma_min': T.SIGMA_MIN, 'sigma_max': T.SIGMA_MAX, 'rho': T.RHO, 'aug': T.AUG_USE, 'sample_steps': 20},
        'sr2': {**two, 'scale': 4, 'parameters': c2['parameters'], 'steps': progress2['step'], 'pictures_seen': progress2['seen']},
        'trained_from_scratch': True, 'data': 'COCO 2017 train2017 photos',
    }
    (args.out / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
