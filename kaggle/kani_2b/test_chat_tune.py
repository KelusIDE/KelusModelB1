"""Focused checks for assistant-only training, isolation and checkpoint compatibility."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_tune as tune


class ChatTuneTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.tokenizer = tune.ka.Tokenizer([])
        self.config = dict(width=16, layers=1, heads=2, context=64)
        self.net = tune.ka.Kani(261, **self.config)

    def test_only_complete_assistant_turns_have_loss(self):
        record = {'messages': [{'role': 'user', 'content': 'Hi'},
                               {'role': 'assistant', 'content': 'Hello!'},
                               {'role': 'user', 'content': 'Another question'},
                               {'role': 'assistant', 'content': 'Far too long ' * 10}]}
        tokens, mask = tune.encode(record, self.tokenizer, 32)
        self.assertEqual(tokens[-1], tune.ka.EOS)
        self.assertEqual(tokens[:5], [tune.ka.BOS, tune.ka.USER, 72, 105, tune.ka.ASSISTANT])
        self.assertFalse(any(mask[:5]))
        self.assertTrue(all(mask[5:]))
        self.assertEqual(sum(mask), 7)
        self.assertIsNone(tune.encode(record, self.tokenizer, 5))

    def test_heldout_questions_and_test_split_never_enter_training(self):
        def row(split, question, answer):
            return dict(split=split, messages=[dict(role='user', content=question), dict(role='assistant', content=answer)])
        train, held = tune.split_records([row('train', 'Hello', 'A'), row('validation', 'hello', 'B'),
                                         row('test', 'Secret', 'C'), row('train', 'Unique', 'D'), row('train', 'Unique', 'D')])
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0]['messages'][0]['content'], 'Unique')
        self.assertEqual(len(held), 1)

    def test_frozen_base_adapter_updates_and_merged_output_agree(self):
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        params = tune.add_lora(self.net, 2, 4)
        opt = torch.optim.AdamW(params, lr=0.01)
        example = tune.encode(dict(messages=[dict(role='user', content='Hi'), dict(role='assistant', content='Hello!')]),
                              self.tokenizer, 32)
        loss = tune.loss_of(self.net, example, 'cpu')
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()
        self.assertTrue(any(torch.count_nonzero(p).item() for n, p in self.net.named_parameters() if n.endswith('.b')))
        plain = tune.ka.Kani(261, **self.config)
        plain.load_state_dict(before)
        for name, value in before.items():
            parts = name.split('.')
            adapted = '.'.join(parts[:-1] + ['base', parts[-1]]) if len(parts) == 4 and parts[2] in tune.TARGETS else name
            torch.testing.assert_close(self.net.state_dict()[adapted], value, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lora.safetensors'
            save_file(tune.lora_state(self.net), path)
            path.with_suffix('.json').write_text(json.dumps(dict(rank=2, alpha=4)))
            tune.merge_lora(plain, path)
        ids = torch.tensor([example[0][:-1]])
        torch.testing.assert_close(plain(ids), self.net(ids), rtol=1e-4, atol=1e-5)

    def test_both_base_checkpoint_formats_load_without_reinitialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save(dict(settings=self.config, net=self.net.state_dict()), folder / 'checkpoint.pt')
            restored = tune.load_model(folder, 'cpu', torch.float32, checkpointing=True)
            torch.testing.assert_close(restored(torch.tensor([[257, 72]])), self.net(torch.tensor([[257, 72]])))
            (folder / 'config.json').write_text(json.dumps(self.config))
            save_file(self.net.state_dict(), folder / 'model.safetensors')
            restored = tune.load_model(folder, 'cpu', torch.float32)
            torch.testing.assert_close(restored.token.weight, self.net.token.weight)

    def test_training_saves_first_step_and_off_cycle_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save(dict(settings=self.config, net=self.net.state_dict()), folder / 'checkpoint.pt')
            (folder / 'kani_tokenizer.json').write_text(json.dumps(self.tokenizer.to_dict()))
            rows = [dict(split=split, messages=[dict(role='user', content=question), dict(role='assistant', content='Hello!')])
                    for split, question in [('train', 'Hi'), ('validation', 'Hey')]]
            data = folder / 'data.jsonl'
            data.write_text('\n'.join(json.dumps(row) for row in rows))
            args = ['chat_tune.py', '--model', str(folder), '--data', str(data), '--out', str(folder / 'out'),
                    '--steps', '3', '--save-every', '3', '--validation', '1', '--rank', '2', '--accum', '1',
                    '--max-tokens', '32', '--checkpointing']
            with patch.object(sys, 'argv', args), patch('torch.backends.mps.is_available', return_value=False), \
                    patch('torch.cuda.is_available', return_value=False):
                tune.main()
            status = json.loads((folder / 'out/status.json').read_text())
            self.assertEqual(status['state'], 'complete')
            self.assertEqual(status['step'], 3)
            self.assertTrue((folder / 'out/lora.safetensors').is_file())
            logged = [json.loads(line)['step'] for line in (folder / 'out/log.jsonl').read_text().splitlines()]
            self.assertEqual(logged, [1, 3])


if __name__ == '__main__':
    unittest.main()
