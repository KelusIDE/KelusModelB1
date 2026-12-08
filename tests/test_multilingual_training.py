from collections import Counter, defaultdict
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from data.make_multilingual_chat import assign_splits, normalized
from kelus.data import Dataset
from kelus.multilingual_train import competing_jobs


def row(name, language='en', split='train', answer='X'):
    return {'family': name, 'language': language, 'split': split,
            'messages': [{'role': 'user', 'content': name}, {'role': 'assistant', 'content': answer}]}


class MultilingualTrainingTests(unittest.TestCase):
    def dataset(self, rows, **options):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / 'instruction.jsonl'
        path.write_text(''.join(json.dumps(value) + '\n' for value in rows))
        return Dataset(path, **options)

    def test_rare_language_receives_equal_training_probability(self):
        rows = [row('common-' + str(i)) for i in range(90)]
        rows += [row('rare', 'ko', answer='Y'), row('val-a', split='validation'), row('val-b', 'ko', 'validation', 'Y')]
        balanced = self.dataset(rows, balance_field='language')
        ordinary = self.dataset(rows)
        draws = []
        for data in (balanced, ordinary):
            rng, count = np.random.default_rng(812), 0
            for _ in range(1000):
                _, targets = data.batch('train', 1, 64, rng, trim=True)
                count += bool((targets == ord('Y')).any())
            draws.append(count)
        self.assertTrue(420 <= draws[0] <= 580, draws)
        self.assertLess(draws[1], 40, draws)
        self.assertEqual(len(balanced.validation), 2)

    def test_invalid_labels_splits_and_leaking_duplicates_rejected(self):
        good = [row('a'), row('b'), row('c', 'ko'), row('d', split='validation')]
        bad = [dict(value) for value in good]
        bad[0].pop('language')
        with self.assertRaisesRegex(ValueError, 'nonempty balancing field'):
            self.dataset(bad, balance_field='language')
        bad = [dict(value) for value in good]
        bad[1]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'explicit train/validation'):
            self.dataset(bad, balance_field='language')
        with self.assertRaisesRegex(ValueError, 'conflicting split'):
            self.dataset(good + [{**good[0], 'split': 'validation'}], balance_field='language')

    def test_split_groups_keep_related_and_duplicate_prompts_together(self):
        rows = [row(f'task-{i}', language=lang) for lang in ('en', 'ko') for i in range(60)]
        rows[1]['messages'][0]['content'] = '  SHARED\nQuestion  '
        rows[75]['messages'][0]['content'] = 'shared question'
        rows[3]['family'] = rows[80]['family']
        answer = 'A shared long response that should not appear on opposite sides of a split. ' * 3
        rows[8]['messages'][1]['content'] = answer
        rows[90]['messages'][1]['content'] = answer
        assign_splits(rows)
        self.assertEqual(rows[1]['split'], rows[75]['split'])
        self.assertEqual(rows[3]['split'], rows[80]['split'])
        self.assertEqual(rows[8]['split'], rows[90]['split'])
        for lang in ('en', 'ko'):
            self.assertEqual({r['split'] for r in rows if r['language'] == lang}, {'train', 'test', 'validation'})

    def test_queue_waits_for_runner_and_training_but_not_its_own_shell(self):
        processes = '\n'.join([
            '31 zsh training-runs/cide-4-7.sh',
            '32 /opt/python -u -m kelus.gpu_train instruct --data anything',
            '33 /opt/Python -m kelus.site_kinds_eval --checkpoint anything',
            '34 /bin/zsh -c ps -axo pid,command -m kelus.gpu_train',
            '35 /opt/python -u -m kelus.multilingual_train',
            '36 /opt/python unrelated.py'])
        self.assertEqual([job['pid'] for job in competing_jobs(processes)], [31, 32, 33])

    def test_training_and_resume_preserve_balancing_on_cpu(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest('MLX is available only on supported hosts')
        from kelus.gpu_train import instruct
        from kelus.model import Model, Config
        device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, device)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            parent, output, data = folder / 'parent.npz', folder / 'candidate.npz', folder / 'data.jsonl'
            Model(Config(context=32, width=8, heads=2, layers=1, positions='rope')).save(parent)
            rows = [row('a'), row('b', 'ko', answer='Y'), row('c', split='validation'), row('d', 'ko', 'validation', 'Y')]
            data.write_text(''.join(json.dumps(value) + '\n' for value in rows))
            args = SimpleNamespace(out=str(output), overwrite=False, resume=None, init_from=str(parent), context=0,
                                   seed=812, weight_decay=0.01, last_reply_only=False, balance_field='language',
                                   data=str(data), rust_tokenizer=False, validation_examples=None, batch=2, lr=0.00002,
                                   weights_only_best=True, checkpoint_compression_level=1, gradient_checkpointing=False,
                                   steps=1, group_lengths=False, report_every=1, log_every=1)
            with contextlib.redirect_stdout(io.StringIO()):
                instruct(args)
                args.resume, args.init_from, args.balance_field = str(output), None, None
                instruct(args)
            _, header, _ = Model.load(output)
            self.assertEqual(header['metadata']['steps'], 2)
            self.assertEqual(header['metadata']['balance_field'], 'language')
            self.assertIs(header['metadata']['balanced_languages'], True)
            self.assertEqual(header['metadata']['validation_examples'], 2)
            args.balance_field = 'source'
            with self.assertRaisesRegex(SystemExit, 'balancing differs'):
                instruct(args)

    def test_prepared_dataset_has_eight_languages_and_disjoint_families(self):
        folder = Path('data/kani-multilingual-8-v1')
        if not folder.exists():
            self.skipTest('Prepared local data is not distributed with source')
        rows = [json.loads(line) for name in ('instruction.jsonl', 'heldout.jsonl')
                for line in (folder / name).read_text().splitlines()]
        assignments = defaultdict(set)
        for value in rows:
            assignments[('family', value['family'])].add(value['split'])
            for message in value['messages']:
                text = normalized(message['content'])
                if message['role'] == 'user' or len(text) >= 80:
                    assignments[(message['role'], text)].add(value['split'])
        self.assertTrue(all(len(splits) == 1 for splits in assignments.values()))
        for split in ('train', 'validation', 'test'):
            counts = Counter(value['language'] for value in rows if value['split'] == split)
            self.assertEqual(set(counts), {'en', 'ko', 'ja', 'zh-Hans', 'es', 'fr', 'de', 'pt'})
        self.assertLessEqual(max(value['tokens'] for value in rows), 1025)


if __name__ == '__main__':
    unittest.main()
