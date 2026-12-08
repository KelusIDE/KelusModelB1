"""Bounded free-GPU human instruction training, then a separate persona candidate."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

inputs = Path('/kaggle/input')
source = next(inputs.rglob('human-data.json')).parent
parent = next(inputs.rglob('otter-4-12-exact.npz'))
src = Path('/kaggle/working/src')
for package in ('kaggle','kelus'):
    (src/package).mkdir(parents=True, exist_ok=True)
    (src/package/'__init__.py').write_text('')
for name,dest in [('kani_advanced.py','kaggle/kani_advanced.py'),('tokenizer.py','kelus/tokenizer.py'),('kelus_init.py','kelus/__init__.py')]:
    shutil.copy(parent.parent/name,src/dest)
for name,dest in [('kani_instruction.py','kani_instruction.py'),('growth.py','growth.py'),('evaluate.py','persona_eval.py')]:
    shutil.copy(source/name,src/'kaggle'/dest)
env={**os.environ,'PYTHONPATH':str(src),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4'}
report=Path('/kaggle/working/run-status.json')
def status(state,**extra):
    report.write_text(json.dumps({'state':state,'release_approved':False,**extra},indent=2)+'\n')
try:
    status('preflight')
    subprocess.run([sys.executable,'-c', '''import torch
import torch.utils.checkpoint
from kaggle.kani_advanced import Kani
from kaggle.growth import deepen
assert torch.cuda.is_available(), 'GPU required'
n=Kani(300,16,2,2,8)
h={'config':{'width':16,'heads':2,'layers':2}}
n,h,r=deepen(n,h,4)
x=torch.tensor([[261,32,71,98]])
n(x).square().mean().backward()
assert len(n.blocks)==4
assert n.blocks[1].projection.weight.grad.abs().sum()>0
print('Growth parity and new-block gradient checks passed',flush=True)
'''],cwd=src,env=env,check=True)
    stages=[('otter-human-306m','general.jsonl',1200,5400,'8e-6',24),('otter-anime-human','anime-mix.jsonl',400,1800,'2e-6',0)]
    for name,data,steps,seconds,lr,grow in stages:
        out=Path('/kaggle/working')/name
        status('training',stage=name,target_steps=steps,max_seconds=seconds)
        command=[sys.executable,'-m','kaggle.kani_instruction','--checkpoint',str(parent),'--data',str(source/data),'--run',str(out),'--device','cuda','--steps',str(steps),'--batch','1','--accumulate','8','--lr',lr,'--save-every','100','--validation-examples','170','--max-seconds',str(seconds),'--patience','5','--min-delta','0.002','--grow-layers',str(grow),'--display-name',name,'--specialist','chat']
        subprocess.run(command,cwd=src,env=env,check=True)
        shutil.copy(source/'human-data.json',out/'human-data.json')
        shutil.copy(source/'OASST-LICENSE.txt',out/'OASST-LICENSE.txt')
        status('evaluating',stage=name)
        subprocess.run([sys.executable,'-m','kaggle.persona_eval',str(parent),str(out/'best.npz'),str(out/'behavior-probes.json')],cwd=src,env=env,check=True,timeout=480)
        # Retain the best general model; keep only the final stage optimizer for resumption.
        if grow:
            (out/'latest.npz').unlink(missing_ok=True)
            (out/'checkpoint.pt').unlink(missing_ok=True)
        parent=out/'best.npz'
    status('complete',note='Experimental checkpoints require review; no deployment.')
except Exception:
    status('failed',traceback=traceback.format_exc())
    raise
