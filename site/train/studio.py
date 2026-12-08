"""Self-contained Colab training entry point bundled into Studio notebooks."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import numpy as np

ATTRIBUTION = 'Based on Kani Otter 4.12, developed by Kelus. Community derivative; not an official Kelus release.'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rebuild(manifest, weights, out):
    if sha(weights) != manifest['weights_sha256']:
        raise ValueError('The base model checksum did not match. Download it again.')
    floats = np.frombuffer(weights, dtype='<f4')
    parameters = {}
    for tensor in manifest['tensors']:
        name, shape = tensor['name'], tensor['shape']
        if name.endswith('.scale'):
            continue
        size = int(np.prod(shape))
        if tensor.get('dtype') == 'int8':
            values = np.frombuffer(weights, dtype=np.int8, count=size, offset=tensor['byte_offset']).reshape(shape)
            axis = tensor['scale_axis']
            scale = floats[tensor['scale']:tensor['scale'] + shape[1 - axis]]
            data = values.astype('<f4') * np.expand_dims(scale, axis)
        else:
            data = floats[tensor['offset']:tensor['offset'] + size].reshape(shape).copy()
        if not np.isfinite(data).all():
            raise ValueError('The base model contains invalid values.')
        parameters['parameter.' + name] = data
    header = {'format': 'kelus-b1', 'version': 1, 'config': manifest['config'], 'tokenizer': manifest['tokenizer'],
              'metadata': {'display_name': manifest['name'], 'base_weights_sha256': manifest['weights_sha256']}}
    np.savez(out, header=np.array(json.dumps(header)), **parameters)


def export_browser(checkpoint, base, project, recipe_sha, examples_sha, out):
    out.mkdir(parents=True, exist_ok=True)
    result = bytearray(base['bytes'])
    with np.load(checkpoint, allow_pickle=False) as archive:
        header = json.loads(str(archive['header']))
        quantized, scales = {}, {}
        for tensor in base['tensors']:
            if tensor.get('dtype') != 'int8':
                continue
            matrix = archive['parameter.' + tensor['name']]
            axis = tensor['scale_axis']
            scale = np.abs(matrix).max(axis=axis) / 127.0
            scale[scale == 0] = 1
            scales[tensor['name']] = scale.astype('<f4')
            quantized[tensor['name']] = np.clip(np.rint(matrix / np.expand_dims(scale, axis)), -127, 127).astype(np.int8)
        for tensor in base['tensors']:
            if tensor.get('dtype') == 'int8':
                raw, start = quantized[tensor['name']].tobytes(), tensor['byte_offset']
            else:
                value = scales[tensor['name'][:-6]] if tensor['name'].endswith('.scale') else archive['parameter.' + tensor['name']]
                raw, start = np.ascontiguousarray(value, dtype='<f4').tobytes(), tensor['offset'] * 4
            if start < 0 or start + len(raw) > len(result):
                raise ValueError('Export tensor layout is invalid.')
            result[start:start + len(raw)] = raw
    manifest = copy.deepcopy(base)
    manifest.update(name=project['name'], codename=project['name'] + ' · community fine-tune',
                    weights_sha256=sha(result), source_checkpoint_sha256=sha(Path(checkpoint).read_bytes()),
                    license='Apache-2.0', attribution=ATTRIBUTION,
                    provenance={'format': 'kani-training-v1', 'base_id': 'otter-4-12',
                        'base_weights_sha256': base['weights_sha256'], 'creator_uid': project.get('creatorUid'),
                        'project_id': project['id'], 'recipe_sha256': recipe_sha, 'examples_sha256': examples_sha,
                        'trainer_sha256': sha(Path(__file__).read_bytes()),
                        'source': 'https://github.com/KelusIDE/KelusModelB1'})
    metadata = header['metadata']
    manifest['training'] = {key: metadata.get(key) for key in ('steps', 'validation_loss', 'training_examples', 'validation_examples')}
    if manifest['weights_sha256'] == base['weights_sha256']:
        raise ValueError('No exported weight changes were detected. Try more examples or the longer recipe.')
    (out / 'b1.bin').write_bytes(result)
    (out / 'b1.json').write_text(json.dumps(manifest) + '\n')
    return manifest


def validate_project(project):
    if not isinstance(project.get('name'), str) or not 3 <= len(project['name'].strip()) <= 60 or re.search(r'\b(official|kelus)\b', project['name'], re.I):
        raise ValueError('Choose your own model name (3–60 characters).')
    if not isinstance(project.get('goal'), str) or not 10 <= len(project['goal']) <= 1000:
        raise ValueError('Describe your model in 10–1,000 characters.')
    if project.get('recipe') not in ('quick', 'practice'):
        raise ValueError('Choose a supported training recipe.')
    examples = project.get('examples')
    if not isinstance(examples, list) or len(examples) > 500:
        raise ValueError('Use at most 500 examples.')
    counts = {'train': 0, 'validation': 0}
    seen_q, seen_a = set(), {}
    rows = []
    for example in examples:
        split = example.get('split')
        if split not in counts:
            raise ValueError('Every example needs a practice/check split.')
        q, a = example.get('question'), example.get('answer')
        if any(not isinstance(value, str) or not value.strip() or len(value) > 1800 for value in (q, a)):
            raise ValueError('Questions and answers must be nonempty and at most 1,800 characters.')
        nq, na = ' '.join(q.lower().split()), ' '.join(a.lower().split())
        if nq in seen_q or na in seen_a and seen_a[na] != split:
            raise ValueError('Duplicate questions or shared practice/check answers. Edit the examples in Kani.')
        seen_q.add(nq); seen_a[na] = split; counts[split] += 1
        rows.append({'split': split, 'messages': [{'role': 'user', 'content': q.strip()}, {'role': 'assistant', 'content': a.strip()}]})
    if counts['train'] < 8 or counts['validation'] < 2:
        raise ValueError('Add at least 8 practice examples and 2 independent check examples.')
    return rows


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('Choose Runtime → Change runtime type → T4 GPU, then run the notebook again. GPU availability depends on Colab.')
    project = json.loads(args.project.read_text())
    rows = validate_project(project)
    root = Path.cwd()
    base = json.loads((root / 'base.json').read_text())
    import urllib.request
    url = 'https://kani-models.chatgpt-ai-5-2o2.workers.dev/v1/otter-4-12/' + base['weights_sha256'] + '/b1.bin'
    print('1/4 Downloading your Kani starting model…', flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        weights = response.read(base['bytes'] + 1)
    if len(weights) != base['bytes']:
        raise ValueError('The base download was incomplete. Run this cell again.')
    rebuild(base, weights, root / 'parent.npz')
    del weights; gc.collect()
    data = ''.join(json.dumps(row) + '\n' for row in rows).encode()
    (root / 'examples.jsonl').write_bytes(data)
    settings = {'steps': 100 if project['recipe'] == 'quick' else 300, 'batch': 1, 'accumulate': 8,
                'lr': 2e-5, 'max_seconds': 1800, 'save_every': 25}
    settings_bytes = json.dumps(settings, sort_keys=True).encode()
    print('2/4 Learning from your examples. Lower loss is useful, but check the actual answers too.', flush=True)
    run = root / 'run'
    command = [sys.executable, '-m', 'kaggle.kani_instruction', '--checkpoint', str(root / 'parent.npz'),
               '--data', str(root / 'examples.jsonl'), '--run', str(run), '--device', 'cuda',
               '--display-name', project['name'], '--specialist', 'chat', '--validation-examples', '100']
    for flag, key in [('steps', 'steps'), ('batch', 'batch'), ('accumulate', 'accumulate'), ('lr', 'lr'),
                      ('max-seconds', 'max_seconds'), ('save-every', 'save_every')]:
        command += ['--' + flag, str(settings[key])]
    subprocess.run(command, check=True)
    print('3/4 Packing browser-ready model files…', flush=True)
    destination = root / 'your-kani'
    manifest = export_browser(run / 'best.npz', base, project, sha(settings_bytes), sha(data), destination)
    (destination / 'LICENSE').write_text((root / 'LICENSE').read_text())
    (destination / 'NOTICE').write_text(ATTRIBUTION + '\nSource: https://github.com/KelusIDE/KelusModelB1\n'
        'Base model: Kani Otter 4.12. Original training also includes SODA by Kim et al. (2023), CC BY 4.0.\n'
        'https://huggingface.co/datasets/allenai/soda\nhttps://creativecommons.org/licenses/by/4.0/\n')
    (destination / 'MODEL_CARD.md').write_text('# ' + project['name'] + '\n\n' + project['goal'] + '\n\n' + ATTRIBUTION +
        '\n\nAn experimental community fine-tune. Check answers before relying on them.\n'
        'The original private examples are not included in this publishing package.\n')
    (destination / 'training-record.json').write_text(json.dumps({'provenance': manifest['provenance'],
        'training': manifest['training'], 'recipe': settings, 'release_approved': False}, indent=2) + '\n')
    with zipfile.ZipFile(root / 'your-kani.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for file in destination.iterdir(): archive.write(file, file.name)
    print('4/4 Done! Download your-kani.zip, unzip it, and return to Kani → Train → Test & publish.', flush=True)
    print('Check answers, ordinary tasks, and requests to change tone. Training completion is not a quality certificate.', flush=True)


if __name__ == '__main__':
    main()
