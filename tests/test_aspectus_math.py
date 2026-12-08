from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kaggle/aspectus'))
from math_data import eval_rows, expression_key, get_font, prepare, result, sampling_weights


class MathTests(unittest.TestCase):
    def test_labels_and_commutative_groups(self):
        self.assertEqual([result(45, 5, op) for op in ['add', 'subtract', 'multiply', 'divide']], [50, 40, 225, 9])
        self.assertEqual(result(0, 3, 'divide'), 0)
        for a, b in [(1, 0), (7, 2)]:
            with self.assertRaises(ValueError):
                result(a, b, 'divide')
        for op in ['add', 'multiply']:
            self.assertEqual(expression_key(7, 3, op), expression_key(3, 7, op))
        self.assertNotEqual(expression_key(7, 3, 'subtract'), expression_key(3, 7, 'subtract'))

    def test_sampler_preserves_curriculum_and_balances_operations(self):
        rows = ([dict(category='read-number')] * 100 + [dict(category='read-operand')] * 20
                + [dict(category='solve-add')] * 1000 + [dict(category='solve-divide')] * 10
                + [dict(category='photo', replay=True)] * 30)
        for stage, read, solve in [('reading', .65, .25), ('solving', .35, .55)]:
            totals = defaultdict(float)
            for row, weight in zip(rows, sampling_weights(rows, stage)):
                totals[row['category']] += weight
            self.assertAlmostEqual(sum(totals.values()), 1)
            self.assertAlmostEqual(totals['read-number'], read / 2)
            self.assertAlmostEqual(totals['read-operand'], read / 2)
            self.assertAlmostEqual(totals['solve-add'], solve / 2)
            self.assertAlmostEqual(totals['solve-divide'], solve / 2)
            self.assertAlmostEqual(totals['photo'], .1)

    def test_printed_data_has_unseen_groups_fonts_and_correct_answers(self):
        self.assertNotEqual(get_font(24, False).path, get_font(24, True).path)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = prepare(root, per_operation=30, variants=2, numbers=100)
            groups, pixels = {}, {}
            self.assertEqual({r['split'] for r in rows}, {'train', 'validation', 'test'})
            for row in rows:
                self.assertEqual(groups.setdefault(row['group'], row['split']), row['split'])
                if row['category'].startswith('solve-'):
                    self.assertEqual(row['answer'], str(result(*row['operands'], row['operation'])))
                if row['image'] not in pixels:
                    with Image.open(root / row['image']) as image:
                        self.assertEqual(image.size, (160, 160))
                        array = np.asarray(image)
                        self.assertGreater(array.std(), 5)
                        digest = hashlib.sha256(array.tobytes()).hexdigest()
                    pixels[row['image']] = digest
            by_hash = {}
            for row in rows:
                self.assertEqual(by_hash.setdefault(pixels[row['image']], row['split']), row['split'])
            selected = eval_rows(rows, 'test', 3)
            self.assertTrue(selected)
            self.assertTrue(all(r['split'] == 'test' for r in selected))
            keys = [(r['group'], r['category']) for r in selected]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertTrue(all(sum(r['category'] == c for r in selected) <= 3 for _, c in keys))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'GPU trainer smoke runs on Kaggle')
    def test_gpu_optimizer_updates_candidate_and_preserves_parent(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('Kaggle GPU required')
        from kani_aspectus import Aspectus, mlx_weights, save_safetensors, read_safetensors
        from train_math import train
        with TemporaryDirectory() as folder:
            root = Path(folder)
            parent, data, replay, out = [root / name for name in ['parent', 'data', 'replay', 'out']]
            parent.mkdir(); replay.mkdir()
            rows = prepare(data, per_operation=30, variants=1, numbers=100)
            row = next(r for r in rows if r['split'] == 'train')
            (replay / 'index.jsonl').write_text(json.dumps(dict(row, source='VQAv2', image=str(data / row['image']))) + '\n')
            config = dict(image_size=32, width=32, heads=4, encoder_layers=1, decoder_layers=1,
                          max_tokens=128, styles=['caption'])
            (parent / 'config.json').write_text(json.dumps(config))
            (parent / 'classes.json').write_text('{"names":["object"]}')
            tokenizer = root / 'tokenizer.json'; tokenizer.write_text('{"kind":"bytes"}')
            model = Aspectus(config, 261, 1)
            save_safetensors(parent / 'latest.safetensors', mlx_weights(model))
            before = hashlib.sha256((parent / 'latest.safetensors').read_bytes()).hexdigest()
            train(SimpleNamespace(parent=parent, tokenizer=tokenizer, data=data, replay=replay, out=out,
                                  batch=2, accumulate=1, steps=2, lr=.001, hours=1))
            status = json.loads((out / 'status.json').read_text())
            self.assertEqual(status['state'], 'complete')
            self.assertFalse(status['released'])
            self.assertTrue(np.isfinite(status['test']['validation_loss']))
            self.assertTrue((out / 'checkpoint.pt').is_file())
            self.assertEqual(before, hashlib.sha256((parent / 'latest.safetensors').read_bytes()).hexdigest())
            original = read_safetensors(parent / 'latest.safetensors')
            latest = read_safetensors(out / 'latest.safetensors')
            self.assertFalse(np.array_equal(original['token.weight'], latest['token.weight']))


if __name__ == '__main__':
    unittest.main()
