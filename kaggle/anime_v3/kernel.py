"""Run the private anime v3 pilot against our existing mounted Otter weights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def main():
    inputs = Path('/kaggle/input')
    settings_paths = list(inputs.rglob('anime-v3-settings.json'))
    if len(settings_paths) != 1:
        raise ValueError('Expected exactly one anime-v3-settings.json input')
    source = settings_paths[0].parent
    settings = json.loads(settings_paths[0].read_text())
    parents = list(inputs.rglob('otter-4-12-exact.npz'))
    if len(parents) != 1:
        raise ValueError('Expected exactly one existing Otter 4.12 parent checkpoint')
    parent = parents[0]
    src = Path('/kaggle/working/src')
    run = Path('/kaggle/working/otter-anime-v3')
    run.mkdir(parents=True, exist_ok=True)
    try:
        for package in ('kaggle', 'kelus'):
            (src / package).mkdir(parents=True, exist_ok=True)
            (src / package / '__init__.py').write_text('')
        for name, destination in [('kani_advanced.py', 'kaggle/kani_advanced.py'),
                                  ('tokenizer.py', 'kelus/tokenizer.py'),
                                  ('kelus_init.py', 'kelus/__init__.py')]:
            shutil.copy(parent.parent / name, src / destination)
        shutil.copy(source / 'kani_instruction.py', src / 'kaggle/kani_instruction.py')
        shutil.copy(source / 'evaluate.py', src / 'kaggle/persona_eval.py')
        environment = {**os.environ, 'PYTHONPATH': str(src), 'PYTHONUNBUFFERED': '1'}
        command = [sys.executable, '-m', 'kaggle.kani_instruction', '--checkpoint', str(parent),
                   '--data', str(source / 'anime-persona-v3.jsonl'), '--run', str(run), '--device', 'cuda',
                   '--steps', str(settings['steps']), '--batch', '2', '--accumulate', '8',
                   '--lr', str(settings['lr']), '--save-every', '50', '--validation-examples', '160',
                   '--max-seconds', '1800', '--patience', '6', '--min-delta', '0.002',
                   '--display-name', 'Kani Anime v3 candidate', '--specialist', 'chat']
        (run / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
        subprocess.run(command, cwd=src, env=environment, check=True)
        subprocess.run([sys.executable, '-m', 'kaggle.persona_eval', str(parent),
                        str(run / 'best.npz'), str(run / 'behavior-probes.json')],
                       cwd=src, env=environment, check=True, timeout=420)
        (run / 'review-required.json').write_text(json.dumps({
            'release_approved': False,
            'reason': 'Inspect raw before/after responses. Completion and lower loss do not establish persona quality.',
            'resume_checkpoint_preserved': (run / 'checkpoint.pt').exists(),
        }, indent=2) + '\n')
    except Exception:
        (run / 'failure.json').write_text(json.dumps({'release_approved': False,
                                                     'traceback': traceback.format_exc()}, indent=2))
        raise
    finally:
        shutil.rmtree(src, ignore_errors=True)


if __name__ == '__main__':
    main()
