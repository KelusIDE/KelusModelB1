"""Kani Pixels Broad v4 (kaggle/pixels_broad/pixels_tpu.py) on the CPU: the JAX Otter matches kelus/model.py, the JAX
U-Net matches the PyTorch one in train.py, and a tiny run trains, measures, draws, exports and continues.
Needs jax + torch (a scratch venv); never runs on a TPU here."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for folder in ('kelus', 'kaggle', 'kaggle/aspectus', 'kaggle/pixels_broad'):
    sys.path.insert(0, str(ROOT / folder))
import pixels_tpu as pt  # noqa: E402
spec = importlib.util.spec_from_file_location('pixels_broad_train', ROOT / 'kaggle/pixels_broad/train.py')
broad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(broad)
from kani_pixels_v3 import UNet  # noqa: E402
from kelus.model import Config, Model  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update('jax_platforms', 'cpu')
UNET = dict(size=16, channels=32, mults=[1, 2], blocks=1, attention=[8], dropout=0.0)


def tiny_otter(path):
    model = Model(Config(context=64, width=64, heads=4, layers=3, positions='rope', tie_embeddings=True, seed=5))
    rng = np.random.default_rng(3)
    for name, p in model.parameters.items():  # not the init: norms and biases away from 1 and 0 too
        p.data = (p.data + rng.normal(0, 0.05, p.data.shape)).astype(np.float32)
    model.save(path)
    return model


def tiny_parent(path):
    torch.manual_seed(4)
    net = UNet(16, 1, 32, [1, 2], 1, [8], 0.0)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    np.savez(path, **{k: v.numpy() for k, v in net.state_dict().items()})
    Path(path).with_suffix('.json').write_text(json.dumps({**UNET, 'model': 'Kani Pixels v3'}))


class PixelsTpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.dir.name)
        cls.otter_path = cls.root / 'weights' / 'kani-otter-4-13.npz'
        cls.otter_path.parent.mkdir()
        cls.otter = tiny_otter(cls.otter_path)
        cls.parent_path = cls.root / 'weights' / 'kani-pixels-v3.npz'
        tiny_parent(cls.parent_path)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_otter_states_match_kelus_model(self):
        tokenizer_value, config, weights = pt.load_otter(self.otter_path, 3)
        config = {**config}
        net = pt.build({**UNET, 'sample_steps': 2}, config, matmul='float32')
        ids = np.array([[pt.BOS, 72, 101, 108, 108, 111, pt.EOS] + [pt.PAD] * 3,
                        [pt.BOS, 99, 97, 116, pt.EOS] + [pt.PAD] * 5], np.int32)
        states = np.array(net['otter']({k: jnp.asarray(v) for k, v in weights.items()}, jnp.asarray(ids)))
        p = self.otter.parameters
        x = states
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * p['final.gain'].data + p['final.bias'].data
        logits = x @ p['token'].data.T
        expected = self.otter(ids)
        expected = getattr(expected, 'data', expected)
        np.testing.assert_allclose(logits, expected, rtol=2e-4, atol=2e-4)

    def test_unet_matches_pytorch_caption_unet(self):
        text_width = 64
        params, frozen = pt.initial_weights(self.parent_path, UNET, text_width, seed=9)
        rng = np.random.default_rng(1)
        for k in params:  # wake the zero-initialized outputs so every path counts
            if k.startswith('text_cross') and '.out.' in k:
                params[k] = rng.normal(0, 0.05, params[k].shape).astype(np.float32)
        self.assertEqual(sorted({k.split('.')[1] for k in params if k.startswith('text_cross')}), ['down2', 'mid0', 'up0', 'up1'])
        torch_net = broad.CaptionUNet({**UNET, 'text_width': text_width, 'text_heads': 4, 'text_layers': 1,
                                       'context': 8, 'vocab_size': 261}).eval()
        state = {k: torch.from_numpy(v) for k, v in params.items() if not k.startswith(('text_norm', 'text_projection'))}
        state['fourier.freqs'] = torch.from_numpy(frozen['fourier.freqs'])
        state['label.weight'] = torch.from_numpy(frozen['null_label'][None])
        missing, unexpected = torch_net.load_state_dict(state, strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all(k.startswith(('text_embedding', 'text_position', 'text_encoder', 'text_projection')) for k in missing))
        x = rng.normal(size=(2, 3, 16, 16)).astype(np.float32)
        c_noise = np.array([0.3, -0.8], np.float32)
        cond = rng.normal(0, 0.3, (2, 128)).astype(np.float32)
        words = rng.normal(size=(2, 5, text_width)).astype(np.float32)
        keep = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], bool)
        torch_net.encode_text = lambda ids: (torch_net.label.weight[0] + torch.from_numpy(cond), torch.from_numpy(words),
                                             torch.from_numpy(keep))
        with torch.no_grad():
            expected = torch_net(torch.from_numpy(x), torch.from_numpy(c_noise), None).numpy()
        net = pt.build({**UNET, 'sample_steps': 2}, {'width': 64, 'heads': 4}, matmul='float32')
        got = net['unet']({k: jnp.asarray(v) for k, v in params.items()}, {k: jnp.asarray(v) for k, v in frozen.items()},
                          jnp.asarray(x.transpose(0, 2, 3, 1)), jnp.asarray(c_noise), jnp.asarray(cond),
                          jnp.asarray(words), jnp.asarray(keep))
        np.testing.assert_allclose(np.array(got).transpose(0, 3, 1, 2), expected, rtol=1e-4, atol=1e-4)
        # cross-attention starts silent: with the zero outputs of initial_weights the caption changes nothing but the
        # pooled vector
        fresh, _ = pt.initial_weights(self.parent_path, UNET, text_width, seed=9)
        fresh = {k: jnp.asarray(v) for k, v in fresh.items()}
        f = {k: jnp.asarray(v) for k, v in frozen.items()}
        a = net['unet'](fresh, f, jnp.asarray(x.transpose(0, 2, 3, 1)), jnp.asarray(c_noise), jnp.asarray(cond), jnp.asarray(words), jnp.asarray(keep))
        b = net['unet'](fresh, f, jnp.asarray(x.transpose(0, 2, 3, 1)), jnp.asarray(c_noise), jnp.asarray(cond), jnp.asarray(-words), jnp.asarray(keep))
        np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-6)

    def test_tiny_run_trains_measures_draws_and_continues(self):
        data = self.root / 'input' / 'aspectus-data'
        rng = np.random.default_rng(0)
        words = ['red bus', 'green field', 'blue boat', 'white cat', 'yellow bird']
        for source, count in (('coco', 60), ('diffusiondb', 20)):
            folder = data / source
            folder.mkdir(parents=True)
            rows, blob = [], io.BytesIO()
            for i in range(count):
                picture = Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8))
                start = blob.tell()
                picture.save(blob, format='JPEG')
                caption = f'a {words[i % 5]} on the left' if i % 2 else f'a {words[i % 5]}'
                rows.append({'id': f'{source}-{i:04d}', 'split': 'validation' if i < 20 else 'train',
                             'captions': {'short': [caption], 'prompt': ['ignored']}, 'shard': 'shard-0.bin',
                             'offset': start, 'length': blob.tell() - start})
            (folder / 'shard-0.bin').write_bytes(blob.getvalue())
            (folder / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        run = self.root / 'working' / 'pixels-broad-v4'

        def args(steps, phase_lr=0.0, matmul='bfloat16', accum=1):
            values = {k: None for k in pt.DEFAULTS}
            values.update(batch=8, eval_every=3, eval_pictures=16, text_layers=2, sample_steps=3, size=16, chunk=8,
                          warmup=2, steps=steps)
            return types.SimpleNamespace(
                command='train', input=str(self.root), run=str(run), work=str(self.root / 'work'),
                otter=str(self.otter_path), parent=str(self.parent_path), workers=2, hours=1.0, plan_hours=0.0,
                save_minutes=30.0, eval_batch=8, matmul=matmul, require_tpu=0, phase_lr=phase_lr, accum=accum, **values)

        pt.train(args(4))
        status = json.loads((run / 'status.json').read_text())
        self.assertEqual((status['state'], status['step']), ('complete', 4))
        self.assertIn('caption_gap', status['validation'])
        self.assertEqual(list(status['validation'].keys())[0], 'coco')  # DiffusionDB is not measured or trained on
        config = json.loads((run / 'config.json').read_text())
        self.assertEqual((config['size'], config['text_width'], config['source_weights']['diffusiondb']), (16, 64, 0.0))
        for name in ('samples-000000.png', 'samples-000003.png', 'samples-000004.png', 'baseline.json', 'kani-pixels-broad-v4.npz'):
            self.assertTrue((run / name).exists(), name)
        with Image.open(run / 'samples-000004.png') as grid:
            self.assertEqual(grid.size, (16 * 8 * 2, 16 * 2 * 2))
        with np.load(run / 'kani-pixels-broad-v4.npz') as z:
            self.assertIn('text_cross.mid0.kv.weight', z.files)
            self.assertEqual(z['label.weight'].shape, (1, 128))
            self.assertTrue(all(np.isfinite(z[k]).all() for k in z.files))
        before = np.load(run / 'checkpoint.npz')['p.out.weight']
        pt.train(args(6))
        progress = json.loads((run / 'progress.json').read_text())
        self.assertEqual((progress['step'], progress['sessions']), (6, 2))
        self.assertFalse(np.array_equal(before, np.load(run / 'checkpoint.npz')['p.out.weight']))
        # a finished run continues with a new learning rate phase, the batch split in 2 slices as on a T4
        before = np.load(run / 'checkpoint.npz')['p.out.weight']
        pt.train(args(9, phase_lr=5e-5, accum=2))  # float16 needs a GPU (CPU dot has no F16_F16_F32)
        self.assertFalse(np.array_equal(before, np.load(run / 'checkpoint.npz')['p.out.weight']))
        config = json.loads((run / 'config.json').read_text())
        self.assertEqual((config['phase_start'], config['phase_lr'], config['steps']), (6, 5e-5, 9))
        self.assertEqual(json.loads((run / 'status.json').read_text())['state'], 'complete')
        self.assertEqual(json.loads((run / 'progress.json').read_text())['step'], 9)

    def test_schedule_and_ema(self):
        config = {**pt.DEFAULTS, 'steps': 1000, 'warmup': 100}
        self.assertAlmostEqual(pt.schedule(config, 0), config['lr'] / 100)
        self.assertAlmostEqual(pt.schedule(config, 99), config['lr'])
        self.assertAlmostEqual(pt.schedule(config, 1000), config['lr'] * config['min_lr_ratio'])
        self.assertLess(pt.ema_beta(config, 256, 256), pt.ema_beta(config, 256, 10_000_000))
        self.assertAlmostEqual(pt.ema_beta(config, 256, 10 ** 9), 0.5 ** (256 / 500_000))
        phase = {**config, 'phase_start': 1000, 'phase_lr': 5e-5, 'steps': 3000}
        self.assertAlmostEqual(pt.schedule(phase, 1000), 5e-5 / 100)
        self.assertAlmostEqual(pt.schedule(phase, 1099), 5e-5)
        self.assertAlmostEqual(pt.schedule(phase, 3000), 5e-5 * config['min_lr_ratio'])


if __name__ == '__main__':
    unittest.main()
