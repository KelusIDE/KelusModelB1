import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kaggle/aspectus'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kelus'))
from vqa_data import pack, pixels, prefix, worksheets, write_rows
from kelus.tokenizer import ByteTokenizer


class VQATests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Precision regression requires torch')
    def test_t4_precision_avoids_parent_activation_overflow(self):
        import torch
        from train_vqa import training_precision, autocast
        with patch('torch.cuda.get_device_capability', return_value=(7, 5)):
            self.assertEqual(training_precision(torch.device('cuda')), 'fp32')
        with patch('torch.cuda.get_device_capability', return_value=(8, 0)):
            self.assertEqual(training_precision(torch.device('cuda')), 'bf16')
        device = torch.device('cpu')
        layer = torch.nn.Linear(128, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1000)
            x = torch.ones(1, 128)
            with torch.autocast('cpu', dtype=torch.float16):
                self.assertFalse(bool(layer(x).isfinite().all()))
            with autocast(device, training_precision(device)):
                self.assertTrue(bool(layer(x).isfinite().all()))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch training smoke requires torch')
    def test_training_writes_candidate_without_changing_parent(self):
        import torch
        from kani_aspectus import Aspectus, mlx_weights, save_safetensors, read_safetensors
        from train_vqa import train
        torch.set_num_threads(2)
        with TemporaryDirectory() as folder:
            root = Path(folder); parent = root / 'parent'; parent.mkdir()
            data = root / 'data'; data.mkdir(); out = root / 'run'
            config = dict(image_size=32, width=32, heads=4, encoder_layers=1, decoder_layers=1,
                          max_tokens=128, styles=['caption'])
            (parent / 'config.json').write_text(json.dumps(config))
            (parent / 'classes.json').write_text(json.dumps({'names': ['object']}))
            tokenizer = root / 'tokenizer.json'; tokenizer.write_text('{"kind":"bytes"}')
            model = Aspectus(config, 261, 1)
            save_safetensors(parent / 'best.safetensors', mlx_weights(model))
            before = hashlib.sha256((parent / 'best.safetensors').read_bytes()).hexdigest()
            rows = worksheets(data, 160)
            chosen = [r for r in rows if r['split'] == 'train'][:8] + [r for r in rows if r['split'] == 'validation'][:2]
            write_rows(data, chosen)
            train(SimpleNamespace(parent=parent, tokenizer=tokenizer, data=data, out=out, batch=2,
                                  steps=2, accumulate=1, lr=.01, hours=1, workers=0))
            status = json.loads((out / 'status.json').read_text())
            self.assertEqual(status['state'], 'complete')
            self.assertFalse(status['released'])
            self.assertTrue(np.isfinite(status['validation_loss']))
            self.assertEqual(before, hashlib.sha256((parent / 'best.safetensors').read_bytes()).hexdigest())
            original = read_safetensors(parent / 'best.safetensors')
            latest = read_safetensors(out / 'latest.safetensors')
            self.assertFalse(np.array_equal(original['token.weight'], latest['token.weight']))
            failed = root / 'failed'
            with patch('train_vqa.evaluate', return_value={'validation_loss': float('nan')}):
                with self.assertRaisesRegex(RuntimeError, 'Nonfinite baseline loss'):
                    train(SimpleNamespace(parent=parent, tokenizer=tokenizer, data=data, out=failed, batch=2,
                                          steps=2, accumulate=1, lr=.01, hours=1, workers=0))
            self.assertEqual(json.loads((failed / 'status.json').read_text())['state'], 'failed')
            self.assertFalse((failed / 'latest.safetensors').exists())
            self.assertEqual(before, hashlib.sha256((parent / 'best.safetensors').read_bytes()).hexdigest())

    def test_answer_loss_mask_includes_eos_but_excludes_question_and_padding(self):
        tokens, mask = pack(ByteTokenizer(), 'Read?', 'cat', 80)
        lead = 1 + len(prefix('Read?').encode())
        self.assertEqual(tokens[0], 257)
        self.assertEqual(mask[:lead - 1].sum(), 0)
        self.assertEqual(mask.sum(), 5)
        self.assertEqual(tokens[1:][mask.astype(bool)].tolist(), [32, 99, 97, 116, 258])
        for q, a in [('', 'cat'), ('Read?', ''), ('x' * 100, 'cat')]:
            with self.assertRaises(ValueError):
                pack(ByteTokenizer(), q, a, 80)

    def test_resize_keeps_entire_worksheet(self):
        image = Image.new('RGB', (300, 100), 'red')
        out = pixels(image, 160)
        np.testing.assert_array_equal(out[80, 0], [255, 0, 0])
        np.testing.assert_array_equal(out[80, -1], [255, 0, 0])
        np.testing.assert_array_equal(out[0, 80], [255, 255, 255])

    def test_generated_images_have_no_pixel_leakage_and_multiple_questions(self):
        with TemporaryDirectory() as folder:
            rows = worksheets(folder, 1200)
            seen, questions = {}, {}
            for row in rows:
                with Image.open(Path(folder) / row['image']) as image:
                    digest = hashlib.sha256(image.tobytes()).hexdigest()
                self.assertEqual(seen.setdefault(digest, row['split']), row['split'])
                questions.setdefault(row['image_id'], set()).add(row['question'])
            self.assertEqual({r['split'] for r in rows}, {'train', 'validation', 'test'})
            self.assertTrue(all(len(q) >= 2 for q in questions.values()))
            write_rows(folder, rows)
            bad = dict(rows[0], split='test' if rows[0]['split'] == 'train' else 'train')
            with self.assertRaises(ValueError):
                write_rows(folder, rows + [bad])


if __name__ == '__main__':
    unittest.main()
