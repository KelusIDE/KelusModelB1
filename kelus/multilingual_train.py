"""Queue one local eight-language Kani pilot after other training finishes, then compare it with the parent.

    .venv/bin/python -m kelus.multilingual_train --parent checkpoints/kani-otter-4-13-release.npz

It waits for competing training jobs, trains with kelus.gpu_train instruct (balanced by language), and writes
per-language validation NLL for the parent and the candidate to the run folder.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - The default --parent may not exist in your clone. Pass the checkpoint you want to start from.
# - Lower per-language NLL is a good sign, but it does not prove the model writes fluent text. Have a speaker of each
#   language read sample replies before you use the candidate.
# - Small models have limited room. Adding languages can make English worse, so run your English tests on the
#   candidate too.
# - Keep each language's data balanced (the trainer uses --balance-field language). Otherwise the largest language
#   takes over.

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def competing_jobs(processes):
    jobs = []
    for line in processes.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) < 2:
            continue
        pid, command = fields
        if int(pid) == os.getpid():
            continue
        parts = command.split()
        if parts[0] in ('zsh', '/bin/zsh') and len(parts) == 2 and parts[1].endswith('/cide-4-7.sh'):
            jobs.append({'pid': int(pid), 'job': 'Cide 4.7 runner'})
        elif '-m' in parts and ('python' in Path(parts[0]).name.lower()):
            index = parts.index('-m')
            module = parts[index + 1] if index + 1 < len(parts) else ''
            if module.startswith('kelus.') and ('train' in module or 'eval' in module) and module != 'kelus.multilingual_train':
                jobs.append({'pid': int(pid), 'job': module})
    return jobs


def run(args):
    os.chdir(ROOT)
    folder = ROOT / args.run
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = folder / 'status.json'

    def status(phase, **values):
        value = {'phase': phase, 'pid': os.getpid(), 'target_steps': args.steps, 'data': str(args.data),
                 'output': str(args.out), 'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values}
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(status_path)
        print(json.dumps(value), flush=True)

    def command(argv, name):
        with (folder / f'{name}.log').open('a') as log:
            subprocess.run([sys.executable, '-u', '-m', *argv], check=True, stdout=log, stderr=subprocess.STDOUT)

    try:
        status('queued')
        while not args.alongside:
            processes = subprocess.check_output(['ps', '-axo', 'pid=,command='], text=True)
            jobs = competing_jobs(processes)
            if not jobs:
                break
            status('waiting_for_other_training', waiting_for=jobs)
            time.sleep(30)
        if shutil.disk_usage(ROOT).free < 10 * 1024 ** 3:
            raise RuntimeError('Under 10 GiB free: preserve checkpoints and free disk space before restarting the queue')
        manifest = json.loads((args.data / 'manifest.json').read_text())
        for path, expected in [(args.parent, manifest['parent_sha256']),
                               (args.data / 'instruction.jsonl', manifest['instruction_sha256']),
                               (args.data / 'heldout.jsonl', manifest['heldout_sha256'])]:
            if digest(path) != expected:
                raise ValueError(f'Prepared input changed: {path}')
        recipe = {'parent': str(args.parent), 'parent_sha256': manifest['parent_sha256'],
                  'data_sha256': manifest['instruction_sha256'], 'steps': args.steps, 'batch': 2,
                  'learning_rate': 0.00002, 'balance_field': 'language', 'languages': manifest['languages'],
                  'context': manifest['context'], 'memory_gb': 9, 'cloud_charges': False}
        recipe_path = folder / 'recipe.json'
        if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
            raise ValueError('Existing recipe differs: use a new run directory')
        recipe_path.write_text(json.dumps(recipe, indent=2) + '\n')
        if not (folder / 'baseline.json').exists():
            status('evaluating_baseline')
            command(['kelus.multilingual_eval', '--checkpoint', str(args.parent), '--data', str(args.data),
                     '--out', str(folder / 'baseline.json')], 'baseline')
        done = 0
        if args.out.exists():
            import numpy as np
            with np.load(args.out) as archive:
                header = json.loads(str(archive['header']))
            done = header['metadata']['steps']
            if header['metadata']['data_sha256'] != manifest['instruction_sha256']:
                raise ValueError('Existing checkpoint uses a different dataset')
        if done < args.steps:
            status('training', completed_steps=done, progress_log=str(args.out.with_suffix('.training.jsonl')))
            command(['kelus.gpu_train', 'instruct', '--resume' if done else '--init-from', str(args.out if done else args.parent),
                     '--data', str(args.data / 'instruction.jsonl'), '--out', str(args.out), '--steps', str(args.steps - done),
                     '--batch', '2', '--lr', '0.00002', '--balance-field', 'language', '--log-every', '250',
                     '--report-every', '25', '--rust-tokenizer', '--gradient-checkpointing', '--weights-only-best',
                     '--checkpoint-compression-level', '1', '--memory-gb', '9'], 'train')
        status('evaluating_candidate')
        best = args.out.with_suffix('.best.npz')
        command(['kelus.multilingual_eval', '--checkpoint', str(best), '--data', str(args.data),
                 '--out', str(folder / 'candidate.json')], 'candidate')
        baseline = json.loads((folder / 'baseline.json').read_text())
        candidate = json.loads((folder / 'candidate.json').read_text())
        comparison = {lang: {'baseline_nll': baseline['per_language'][lang]['assistant_token_nll'],
                             'candidate_nll': candidate['per_language'][lang]['assistant_token_nll']}
                      for lang in manifest['languages']}
        (folder / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
        status('awaiting_language_review', completed_steps=args.steps, candidate=str(best), fluency_verified=False,
               comparison=str(folder / 'comparison.json'))
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Queue one local eight-language Kani pilot after existing training and evaluations.')
    parser.add_argument('--parent', type=Path, default=Path('checkpoints/kani-otter-4-12-release.npz'))
    parser.add_argument('--data', type=Path, default=Path('data/kani-multilingual-8-v1'))
    parser.add_argument('--out', type=Path, default=Path('checkpoints/kani-multilingual-8-v1.npz'))
    parser.add_argument('--run', type=Path, default=Path('training-runs/kani-multilingual-8-v1'))
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--alongside', action='store_true',
                        help='start now, next to other training (the user asked for this on 2026-11-08; 24 GB Mac, so close big apps first)')
    options = parser.parse_args()
    if options.steps <= 0:
        parser.error('--steps must be positive')
    run(options)
