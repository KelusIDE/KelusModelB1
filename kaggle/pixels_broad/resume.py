from pathlib import Path
import shutil
import urllib.request


RECOVERY_FILES = ('pixels-broad/checkpoint.pt', 'broad-data/images.npy',
                  'broad-data/index.jsonl', 'broad-data/manifest.json')


def fetch_resume_outputs(files, data, checkpoint):
    if set(files) != set(RECOVERY_FILES):
        raise RuntimeError('Recovery must contain exactly the checkpoint and prepared corpus')
    data, checkpoint = Path(data), Path(checkpoint)
    for name in RECOVERY_FILES:
        if not files[name].startswith('https://'):
            raise RuntimeError('Recovery downloads require HTTPS')
        target = checkpoint if name == RECOVERY_FILES[0] else data / Path(name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + '.downloading')
        with urllib.request.urlopen(files[name], timeout=120) as response, temporary.open('wb') as output:
            expected = response.headers.get('Content-Length')
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if temporary.stat().st_size == 0 or (expected and temporary.stat().st_size != int(expected)):
            raise RuntimeError(f'Incomplete recovery output: {name}')
        temporary.replace(target)
        print(f'Recovered {name}: {target.stat().st_size} bytes', flush=True)
    return checkpoint, data


def resume_inputs(input_root):
    matches = list(Path(input_root).glob('**/pixels-broad/checkpoint.pt'))
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly one broad checkpoint, found {len(matches)}')
    checkpoint = matches[0]
    data = checkpoint.parent.parent / 'broad-data'
    missing = [name for name in ('images.npy', 'index.jsonl', 'manifest.json') if not (data / name).is_file()]
    if missing:
        raise RuntimeError(f'Resume corpus missing {missing}; refusing a fresh training run')
    return checkpoint, data
