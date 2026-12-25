import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actions import ACTIONS, parse_pyautogui, screen_action, split_for, validate
from data import from_canvas, isolate, letterbox, pack, point_labels, to_canvas
from model import ComputerVision, initialize
from kani_aspectus import Aspectus, mlx_weights, save_safetensors
from tokenizer import BPETokenizer


class GUITests(unittest.TestCase):
    def test_parse_labels_without_executing_code(self):
        self.assertEqual(parse_pyautogui('pyautogui.click(x=0.2,y=0.7)'), dict(action='click', point=[.2, .7]))
        self.assertEqual(parse_pyautogui("pyautogui.write(message='Hello')")['text'], 'Hello')
        self.assertEqual(parse_pyautogui("pyautogui.hotkey('ctrl','o')")['keys'], ['ctrl', 'o'])
        drag = parse_pyautogui("pyautogui.moveTo(x=.2,y=.3)\npyautogui.dragTo(x=.5,y=.7,button='left')")
        self.assertEqual(drag, dict(action='drag', point=[.2, .3], to=[.5, .7]))
        self.assertEqual(parse_pyautogui('pyautogui.moveTo(x=.2,y=.3)\npyautogui.scroll(-4)'), dict(action='scroll', amount=4., point=[.2, .3]))
        self.assertEqual(parse_pyautogui("computer.terminate(status='success')")['action'], 'done')
        for code in ('__import__("os").system("touch /tmp/should-never-run")', 'pyautogui.click(x=2,y=.5)',
                     'pyautogui.click(x=float("nan"),y=.5)', 'import os', 'pyautogui.keyDown("ctrl")'):
            with self.assertRaises((ValueError, SyntaxError, TypeError)):
                parse_pyautogui(code)

    def test_non_square_screenshot_coordinate_roundtrip(self):
        for dims in ((1920, 1080), (800, 1400)):
            image, transform = letterbox(Image.new('RGB', dims), 448)
            self.assertEqual(image.size, (448, 448))
            for p in ([0., 0.], [.2, .9], [1., 1.]):
                np.testing.assert_allclose(from_canvas(to_canvas(p, transform), transform), p, atol=1e-6)
            with self.assertRaises(ValueError):
                from_canvas([-.1, -.1], transform)
        self.assertEqual(screen_action('click', {}, [[.2, .7]]), dict(action='click', point=[200, 700]))
        with self.assertRaises(ValueError):
            screen_action('click', {'action': 'key', 'keys': ['cmd', 'q']}, [[.2, .7]])

    def test_split_reserves_screenshots_and_tasks(self):
        base = dict(instruction='Click OK', action=dict(action='click', point=[.2, .3]), task_id='one')
        rows = [{**base, 'image_hash': 'same', 'split': s} for s in ('train', 'validation', 'test')]
        rows.append({**base, 'image_hash': 'unique', 'split': 'train'})
        kept = isolate(rows)
        self.assertEqual([(r['image_hash'], r['split']) for r in kept], [('same', 'test'), ('unique', 'train')])
        self.assertEqual(split_for('task-id'), split_for('task-id'))

    def test_assistant_payload_masks_and_visual_gradients(self):
        torch.set_num_threads(1)
        tokenizer = BPETokenizer([])
        config = dict(image_size=32, width=32, heads=4, encoder_layers=1, decoder_layers=1,
                      max_tokens=160, styles=['caption'])
        model = ComputerVision(config, tokenizer.vocab_size, 2)
        _, transform = letterbox(Image.new('RGB', (80, 40)), 32)
        row = dict(instruction='Click OK', history=[], action=dict(action='click', point=[.2, .3]), transform=transform)
        ids, mask, query = pack(tokenizer, row, 160)
        self.assertFalse(mask[:query].any())
        self.assertTrue(mask[query:].any())
        self.assertEqual(ids[np.flatnonzero(mask)[-1] + 1], 258)
        points, keep = point_labels(row['action'], transform)
        batch = [torch.tensor(v)[None] for v in (np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8),
                                                ids, mask, query, ACTIONS.index('click'), points, keep)]
        before = model.pointer_query.weight.detach().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        loss, actions, logits, offsets = model(*batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(model.convolutions[0].weight.grad.abs().sum()), 0)
        opt.step()
        self.assertFalse(torch.equal(before, model.pointer_query.weight))
        coords = model.coordinates(logits, offsets)
        self.assertEqual(coords.shape, (1, 2, 2))
        self.assertTrue(bool(((coords >= 0) & (coords <= 1)).all()))
        with self.assertRaises(ValueError):
            pack(tokenizer, {**row, 'instruction': 'too long ' * 300}, 160)

    def test_own_parent_weights_and_position_resize(self):
        old = dict(image_size=32, width=32, heads=4, encoder_layers=1, decoder_layers=1,
                   max_tokens=64, styles=['caption'])
        parent = Aspectus(old, 261, 2)
        new = {**old, 'image_size': 64, 'max_tokens': 160}
        with tempfile.TemporaryDirectory() as folder:
            save_safetensors(Path(folder) / 'best.safetensors', mlx_weights(parent))
            model = initialize(folder, new, 261, 2)
        torch.testing.assert_close(model.convolutions[0].weight, parent.convolutions[0].weight)
        torch.testing.assert_close(model.token.weight, parent.token.weight)
        self.assertEqual(model.picture_position.shape, (16, 32))
        self.assertEqual(model.token_position.shape, (161, 32))


if __name__ == '__main__':
    unittest.main()
