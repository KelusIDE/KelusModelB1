"""Train two separate descendants of our own Kani v7, leaving v7 itself unchanged.

    python3 data/make_cide.py
    python3 -m kelus.cide_train

Uses the project's NumPy trainer, autograd and AdamW, and writes local exports. Evaluate the new
checkpoints before you choose one.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - A coding model needs a test that runs its code. Write the test before training and run it on the parent first, so
#   you know the starting score.
# - Run model-written code only inside a sandbox (a container or a throwaway user with no network), never directly on
#   your own machine.

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='checkpoints/kani-b2-2f-v7-s10000.npz')
    parser.add_argument('--expert-steps', type=int, default=1500)
    parser.add_argument('--router-steps', type=int, default=1000)
    args = parser.parse_args()
    from .model import Model
    from .export_web import export
    for name, steps, role in [('cide-v1', args.expert_steps, 'coding'), ('kani-cide-v1', args.router_steps, 'router')]:
        output = ROOT / 'checkpoints' / (name + '.npz')
        subprocess.run([sys.executable, '-m', 'kelus.train', '--init-from', args.parent,
                        '--data', f'data/{name}.jsonl', '--out', str(output), '--steps', str(steps),
                        '--batch', '4', '--lr', '0.0001', '--patience', '0', '--last-reply-only',
                        '--log-every', '250', '--seed', '2041'], cwd=ROOT, check=True)
        selected = output.with_name(output.stem + '.best.npz')
        model, header, _ = Model.load(selected)

        release = ROOT / 'checkpoints' / (name + '-release.npz')
        if release.exists():
            raise FileExistsError(release)
        metadata = {**header['metadata'], 'selected_checkpoint': selected.name, 'specialist': role, 'display_name': 'Cide' if role == 'coding' else 'Kani + Cide',
                    'handoff_protocol': 'CIDE', 'training_backend': 'NumPy / Kelus autograd'}
        model.save(release, metadata)
        manifest = export(release, ROOT / 'training-runs/build-exports' / name)
        print(json.dumps({'release': str(release), 'role': role, 'sha256': manifest['weights_sha256']}), flush=True)


if __name__ == '__main__':
    main()
