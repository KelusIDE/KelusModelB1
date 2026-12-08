import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kelus'))
sys.path.insert(0, str(ROOT / 'kaggle'))
spec = importlib.util.spec_from_file_location('pixels_broad_train', ROOT / 'kaggle/pixels_broad/train.py')
broad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(broad)


class BroadPixelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = broad.BPETokenizer([])
        cls.config = dict(size=8, channels=32, mults=[1, 2], blocks=1, attention=[4], dropout=0.,
                          text_width=32, text_heads=4, text_layers=1, context=16, vocab_size=261)

    def test_caption_order_padding_and_real_gradients(self):
        torch.manual_seed(12)
        net = broad.CaptionUNet(self.config).eval()
        with torch.no_grad():
            net.out.weight.normal_(std=.02)
            for layer in net.modules():
                if hasattr(layer, 'conv2'):
                    layer.conv2.weight.normal_(std=.02)
        y = torch.tensor([broad.tokens(t, self.tokenizer, 16) for t in ['cat on dog', 'dog on cat', '']])
        self.assertFalse(torch.equal(y[0], y[1]))
        self.assertEqual(y[2, :2].tolist(), [broad.BOS, broad.EOS])
        image = torch.randn(1, 3, 8, 8).expand(3, -1, -1, -1)
        sigma = torch.ones(3)
        output = broad.denoise(net, image, sigma, y)
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreater((output[0] - output[1]).abs().max().item(), 1e-6)
        self.assertGreater((output[0] - output[2]).abs().max().item(), 1e-6)
        loss = broad.edm_loss(net, image, y)
        loss.backward()
        grad = net.text_embedding.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0.)
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3)
        before = net.text_projection.weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, net.text_projection.weight))

    def test_cross_attention_starts_silent_then_learns_words(self):
        torch.manual_seed(3)
        net = broad.CaptionUNet(self.config)
        self.assertTrue(len(net.text_cross) > 0)
        # zero-initialised: before training the cross-attention changes nothing
        x = torch.randn(2, 3, 8, 8)
        h = torch.randn(2, net.text_cross[next(iter(net.text_cross))].q.in_channels, 4, 4)
        words = torch.randn(2, 16, 32)
        keep = torch.ones(2, 16, dtype=torch.bool)
        cross = net.text_cross[next(iter(net.text_cross))]
        self.assertTrue(torch.equal(cross(h, words, keep), h))
        # two captions, two solid pictures: the right caption must win clearly after a short training
        y = torch.tensor([broad.tokens(t, self.tokenizer, 16) for t in ['red', 'blue']])
        images = torch.full((2, 3, 8, 8), -1.)
        images[0, 0] = 1.
        images[1, 2] = 1.
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=2e-3)
        for _ in range(150):
            i = torch.randint(0, 2, (8,))
            loss = broad.edm_loss(net, images[i], y[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        sigma = torch.full((2,), 2.5)
        noisy = images + torch.randn(images.shape, generator=torch.Generator().manual_seed(0)) * 2.5
        with torch.no_grad():
            right = ((broad.denoise(net, noisy, sigma, y) - images) ** 2).mean()
            wrong = ((broad.denoise(net, noisy, sigma, y.flip(0)) - images) ** 2).mean()
        self.assertLess(right.item(), wrong.item() * .5)

    def test_host_memory_reading(self):
        self.assertGreaterEqual(broad.host_gib(), 0.)

    def test_own_parent_loading_and_checkpoint_roundtrip(self):
        parent = broad.UNet(8, 1, 32, [1, 2], 1, [4], 0.)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'parent.npz'
            np.savez(path, **{k: v.numpy() for k, v in parent.state_dict().items()})
            model = broad.CaptionUNet(self.config)
            broad.warm_start(model, path)
            torch.testing.assert_close(model.inp.weight, parent.inp.weight)
            torch.testing.assert_close(model.label.weight, parent.label.weight[-1:])
            saved = Path(temp) / 'checkpoint.pt'
            broad.atomic_save(dict(net=model.state_dict(), torch_rng=torch.get_rng_state()), saved)
            copy = broad.CaptionUNet(self.config)
            copy.load_state_dict(torch.load(saved, weights_only=True)['net'])
            for a, b in zip(model.parameters(), copy.parameters()):
                torch.testing.assert_close(a, b)

    def test_heldout_evaluation_is_repeatable_and_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            np.save(folder / 'images.npy', np.random.default_rng(9).integers(0, 256, (9, 8, 8, 3), dtype=np.uint8))
            rows = [dict(index=i, split=['train', 'validation', 'test'][i // 3], captions=[f'cat {i}', f'dog {i}']) for i in range(9)]
            text = ''.join(json.dumps(r) + '\n' for r in rows)
            (folder / 'index.jsonl').write_text(text)
            (folder / 'manifest.json').write_text(json.dumps(dict(index_sha256=hashlib.sha256(text.encode()).hexdigest())))
            corpus = broad.Corpus(folder, self.tokenizer, 16)
            self.assertFalse(set(corpus.ids['train']) & set(corpus.ids['validation']))
            self.assertFalse(set(corpus.ids['train']) & set(corpus.ids['test']))
            model = broad.CaptionUNet(self.config)
            a = broad.evaluate(model, corpus, torch.device('cpu'), limit=3, batch=2)
            b = broad.evaluate(model, corpus, torch.device('cpu'), limit=3, batch=2)
            self.assertEqual(a, b)
            self.assertEqual(a['examples'], 3)
            (folder / 'index.jsonl').write_text(text + '\n')
            with self.assertRaisesRegex(ValueError, 'index changed'):
                broad.Corpus(folder, self.tokenizer, 16)

    def test_nonfinite_loss_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'Nonfinite'):
            broad.finite(torch.tensor(float('nan')), 'training loss')


if __name__ == '__main__':
    unittest.main()
