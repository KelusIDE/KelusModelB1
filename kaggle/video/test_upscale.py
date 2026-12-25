"""Tests for the Bora video upscaler: held-out safety, shapes, and a tiny synthetic training run with resume.

    python -m unittest test_upscale -v      (from kaggle/video; CPU is enough)
"""
import json
from pathlib import Path
import tempfile
import unittest

import torch

import upscale_train as U
from data import source_key, split_for


def fake_row(i, category='underwater', source='pexels'):
    return dict(std_path=f'clips_256/shard_{i // 100:05d}/{i:07d}__{source}-{i // 3}__c{i % 3:04d}.mp4', source=source,
                source_file=f'{source}_{i // 3}.mp4', license=U.LICENSES[source], category=category,
                std_frames='37', std_width='256', std_height='256', std_fps='8.0', original_url=f'https://example.invalid/{i}')


class Split(unittest.TestCase):
    def setUp(self):
        self.rows = [fake_row(i) for i in range(3000)]

    def test_only_the_requested_hash_split(self):
        for split in ('train', 'validation'):
            picked = U.pick_rows(self.rows, 50, split)
            self.assertTrue(picked)
            self.assertTrue(all(split_for(source_key(r)) == split for r in picked))

    def test_never_loads_test_assets(self):
        with self.assertRaises(ValueError):
            U.pick_rows(self.rows, 50, 'test')

    def test_train_and_validation_share_no_asset_and_cap_two_per_asset(self):
        train, val = U.pick_rows(self.rows, 400, 'train'), U.pick_rows(self.rows, 50, 'validation')
        self.assertFalse({r['source_key'] for r in train} & {r['source_key'] for r in val})
        counts = {}
        for r in train:
            counts[r['source_key']] = counts.get(r['source_key'], 0) + 1
        self.assertLessEqual(max(counts.values()), 2)

    def test_deterministic(self):
        self.assertEqual([r['std_path'] for r in U.pick_rows(self.rows, 30, 'train')],
                         [r['std_path'] for r in U.pick_rows(list(reversed(self.rows)), 30, 'train')])

    def test_bad_license_and_frame_contract_are_skipped(self):
        bad = [dict(fake_row(i), license='unknown') for i in range(50)] + [dict(fake_row(i + 50), std_frames='30') for i in range(50)]
        self.assertEqual(U.pick_rows(bad, 50, 'train'), [])


class Network(unittest.TestCase):
    def test_shapes_and_any_frame_count(self):
        net = U.VideoSR(**U.TINY).eval()
        for frames, size in [(4, 32), (16, 64)]:
            x = torch.randn(2, frames, 3, size, size)
            out = U.denoise(net, x, torch.full((2,), 0.5), x, torch.zeros(2))
            self.assertEqual(out.shape, x.shape)

    def test_time_layers_start_as_identity(self):
        layer = U.TimeConv(32)
        x = torch.randn(8, 32, 4, 4)
        self.assertTrue(torch.equal(layer(x, 4), x))
        attention = U.TimeAttention(64)
        x = torch.randn(8, 64, 4, 4)
        self.assertTrue(torch.equal(attention(x, 4), x))

    def test_frames_talk_to_each_other(self):
        torch.manual_seed(0)
        net = U.VideoSR(**U.TINY).eval()
        with torch.no_grad():
            for p in net.parameters():  # zero-initialised layers (outputs, time layers) would hide any cross-frame path
                if p.abs().max() == 0:
                    torch.nn.init.normal_(p, std=0.05)
        x = torch.randn(1, 4, 3, 32, 32)
        y = x.clone()
        y[:, 0] += 1
        a, b = (net(v, torch.zeros(1), v, torch.zeros(1)) for v in (x, y))
        self.assertGreater((a[:, 3] - b[:, 3]).abs().max().item(), 0)

    def test_checkpointing_gives_the_same_gradients(self):
        torch.manual_seed(1)
        net = U.VideoSR(**U.TINY)
        with torch.no_grad():
            for p in net.parameters():
                if p.abs().max() == 0:
                    torch.nn.init.normal_(p, std=0.05)
        hr = torch.rand(2, 4, 3, 32, 32) * 2 - 1
        grads = []
        for flag in (False, True):
            net.checkpointing = flag
            net.zero_grad()
            U.loss_fn(net, hr, generator=torch.Generator().manual_seed(3)).backward()
            grads.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]))
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-5))

    def test_shrink_is_box_average(self):
        hr = torch.rand(1, 2, 3, 8, 8)
        self.assertTrue(torch.allclose(U.shrink(hr)[0, 0, :, 0, 0], hr[0, 0, :, :4, :4].mean((1, 2))))

    def test_rejects_sizes_the_unet_cannot_halve(self):
        net = U.VideoSR(**U.TINY)
        with self.assertRaises(ValueError):
            net(torch.zeros(1, 2, 3, 31, 31), torch.zeros(1), torch.zeros(1, 2, 3, 31, 31), torch.zeros(1))


class Training(unittest.TestCase):
    def test_fake_run_scores_saves_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'run'
            common = ['--fake', '--tiny', '--out', str(out), '--device', 'cpu', '--train-per-cluster', '4', '--val-per-cluster', '2',
                      '--batch', '2', '--frames', '4', '--crop', '64', '--eval-every', '10', '--sample-steps', '3', '--warmup', '5']
            first = U.main(common + ['--minutes', '0.4'])
            self.assertGreater(first['steps'], 10)
            for name in ['best.safetensors', 'checkpoint.pt', 'config.json', 'results.json', 'log.jsonl', 'validation-sheet.png',
                         'validation-0-upscaled.mp4', 'validation-0-real.mp4']:
                self.assertTrue((out / name).is_file(), name)
            log = [json.loads(line) for line in (out / 'log.jsonl').read_text().splitlines()]
            self.assertTrue(all(torch.isfinite(torch.tensor(r['loss'])) for r in log if 'loss' in r))
            full = first['full_size']
            for key in ['psnr_sr', 'psnr_bicubic', 'detail_sr', 'detail_real', 'flicker_sr', 'flicker_real']:
                self.assertIn(key, full)
            second = U.main(common + ['--minutes', '0.15', '--resume', str(out / 'checkpoint.pt')])
            self.assertGreater(second['steps'], first['steps'])
            config = json.loads((out / 'config.json').read_text())
            self.assertFalse(config['external_pretrained_weights'])


if __name__ == '__main__':
    unittest.main()
