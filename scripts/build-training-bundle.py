"""Bundle the actual trainer and pinned base description for self-contained Colab notebooks."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {'kaggle/__init__.py': None, 'kaggle/kani_advanced.py': 'kaggle/kani_advanced.py',
         'kaggle/kani_instruction.py': 'kaggle/kani_instruction.py', 'kelus/__init__.py': 'kelus/__init__.py',
         'kelus/tokenizer.py': 'kelus/tokenizer.py', 'studio.py': 'site/train/studio.py', 'base.json': 'site/train/base.json',
         'LICENSE': 'LICENSE'}


def main():
    files = {name: (ROOT / source).read_text() if source else '' for name, source in FILES.items()}
    # Remove a stray Markdown image prefix; retain the complete actual license text.
    files['LICENSE'] = files['LICENSE'][files['LICENSE'].index('                                 Apache License'):]
    result = {'format': 'kani-colab-runtime-v1', 'files': files,
              'sha256': {name: hashlib.sha256(code.encode()).hexdigest() for name, code in files.items()}}
    out = ROOT / 'site/train/runtime-bundle.json'
    out.write_text(json.dumps(result) + '\n')
    print(f'{out}: {out.stat().st_size:,} bytes')


if __name__ == '__main__': main()
