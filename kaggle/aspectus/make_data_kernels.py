"""Writes one free Kaggle CPU kernel per extra picture part (kaggle/aspectus/data_kernels/<name>/): each is build_data.py
itself with its arguments filled in, so it needs no attached dataset and leaves hashtagpro/kani-aspectus-code alone.
Each output (~17 GB, under Kaggle's ~19.5 GB) lands in /kaggle/working/aspectus-data/<part>/, where the trainers find it.

    python kaggle/aspectus/make_data_kernels.py
    KAGGLE_API_TOKEN=... kaggle kernels push -p kaggle/aspectus/data_kernels/<name>
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER = 'hashtagpro'
PARTS = {
    # name: arguments (1.8M pictures each at most)
    'megalith1': ['--sources', 'megalith', '--megalith-from', '0', '--megalith-to', '240'],
    'megalith2': ['--sources', 'megalith', '--megalith-from', '240', '--megalith-to', '480'],
    'megalith3': ['--sources', 'megalith', '--megalith-from', '480', '--megalith-to', '720'],
    'pd12m2': ['--sources', 'pd12m', '--pd12m-from', '16', '--pd12m', '1800000', '--threads', '64'],
    'megalith4': ['--sources', 'megalith', '--megalith-from', '720', '--megalith-to', '959'],
    # pd12m2 takes about 65 files (~28k usable pictures each) from 16, so this starts after it
    'pd12m3': ['--sources', 'pd12m', '--pd12m-from', '84', '--pd12m', '1800000', '--threads', '64'],
}


def main():
    source = (HERE / 'build_data.py').read_text()
    tail = "if __name__ == '__main__':\n    main()\n"
    if not source.endswith(tail):
        raise SystemExit('build_data.py no longer ends with the main() call this script replaces')
    for name, extra in PARTS.items():
        folder = HERE / 'data_kernels' / name
        folder.mkdir(parents=True, exist_ok=True)
        argv = ['build_data.py', '--out', '/kaggle/working/aspectus-data', '--source-name', name, '--hours', '10.5', '--threads', '16'] + extra
        code = source[:-len(tail)] + (
            "if __name__ == '__main__':\n"
            f"    # Kaggle kernel {OWNER}/kani-aspectus-{name}, written by make_data_kernels.py\n"
            "    import sys\n"
            f"    sys.argv = {json.dumps(argv)}\n"
            "    main()\n")
        (folder / f'kani_aspectus_{name}.py').write_text(code)
        (folder / 'kernel-metadata.json').write_text(json.dumps({
            'id': f'{OWNER}/kani-aspectus-{name}', 'title': f'Kani Aspectus {name}', 'code_file': f'kani_aspectus_{name}.py',
            'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_tpu': False,
            'enable_internet': True, 'dataset_sources': [], 'kernel_sources': [], 'competition_sources': []}, indent=2) + '\n')
        print(folder)


if __name__ == '__main__':
    main()
