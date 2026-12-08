"""Kani Aspectus data (free Kaggle CPU session, internet on): build_data.py from dataset hashtagpro/kani-aspectus-code
writes /kaggle/working/aspectus-data (COCO from the attached awsaf49/coco-2017-dataset, DOCCI, PD12M, DiffusionDB)."""
import glob
import shutil
import subprocess
import sys

script = sorted(glob.glob('/kaggle/input/**/build_data.py', recursive=True))
coco = sorted(glob.glob('/kaggle/input/**/coco2017/annotations', recursive=True))
if not script:
    raise SystemExit('Attach dataset hashtagpro/kani-aspectus-code')
shutil.copy(script[0], '/kaggle/working/build_data.py')
subprocess.run([sys.executable, '-u', '/kaggle/working/build_data.py', '--out', '/kaggle/working/aspectus-data',
                '--coco-root', coco[0].rsplit('/annotations', 1)[0] if coco else '', '--hours', '10.5'], check=True)
