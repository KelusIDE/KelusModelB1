"""Package the project's video model and tests for a private KelusCorp run."""
import ast
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TEMPLATE=r'''import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

started=time.monotonic()
src=Path('/kaggle/working/video-src'); src.mkdir(exist_ok=True)
FILES=__FILES__
for name,value in FILES.items(): (src/name).write_text(value)
missing=[package for module,package in [('PIL','pillow'),('requests','requests'),('safetensors','safetensors')] if importlib.util.find_spec(module) is None]
if missing: subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True)
if not shutil.which('ffmpeg'):
    subprocess.run([sys.executable,'-m','pip','install','-q','imageio-ffmpeg'],check=True)
    import imageio_ffmpeg
    (src/'ffmpeg').symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ['PATH']=str(src)+os.pathsep+os.environ['PATH']
import torch
if not torch.cuda.is_available(): raise RuntimeError('Kaggle GPU required')
print(json.dumps(dict(phase='preflight',gpu=torch.cuda.get_device_name(),gpu_count=torch.cuda.device_count(),external_pretrained_weights=False)),flush=True)
subprocess.run([sys.executable,'-m','unittest','test_video','-v'],cwd=src,check=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
# Exercise full video forward/backward on each GPU before downloading the corpus.
probe="""import json,torch
from model import VideoUNet,loss
from data import CLUSTERS
c=dict(size=64,frames=16,fps=8,clusters=CLUSTERS,channels=128,mults=[1,2,2,4],blocks=2,attention=[16,8],dropout=.1)
for i in range(min(2,torch.cuda.device_count())):
 d=torch.device(f'cuda:{i}'); torch.cuda.set_device(d); m=VideoUNet(c).to(d)
 x=torch.randn(1,3,16,64,64,device=d); y=torch.tensor([0],device=d)
 value=loss(m,x,y); value.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
 if not torch.isfinite(value): raise RuntimeError('Nonfinite GPU preflight loss')
 print(json.dumps(dict(phase='gpu_preflight_passed',gpu=i,parameters=sum(p.numel() for p in m.parameters()),loss=float(value.detach()),peak_gib=round(torch.cuda.max_memory_allocated(d)/2**30,2))),flush=True)
 del m,x,y,value; torch.cuda.empty_cache()
"""
subprocess.run([sys.executable,'-c',probe],cwd=src,check=True)
data=Path('/kaggle/working/video-data')
subprocess.run([sys.executable,'-u','data.py','--out',str(data)],cwd=src,check=True)
out=Path('/kaggle/working/kani-video-bora-v1'); out.mkdir(exist_ok=True)
shutil.copy2(src/'APACHE-2.0.txt',out/'CODE-LICENSE.txt')
for name in ['dataset-card.md','standardization.md']: shutil.copy2(data/name,out/name)
hours=min(7.,8.5-(time.monotonic()-started)/3600)
if hours<.5: raise RuntimeError('Insufficient session time left for training')
gpus=min(2,torch.cuda.device_count())
provenance=dict(model='Kani Video Bora v1',source_repo='Ami1ne/Bora',source_revision='0dc571b9a014750663ffe20aa159e84223a98e8f',
                external_pretrained_weights=False,initialization='from scratch',gpu_count=gpus,target_steps=6000,max_training_hours=hours,released=False)
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps(dict(phase='training',**provenance)),flush=True)
command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={gpus}','train.py',
         '--data',str(data),'--out',str(out),'--steps','6000','--hours',str(hours)]
result=subprocess.run(command,cwd=src)
if result.returncode:
 (out/'failure.json').write_text(json.dumps(dict(state='error',exit_code=result.returncode,released=False)))
 raise SystemExit(result.returncode)
print((out/'status.json').read_text(),flush=True)
'''


RESUME = r'''
import hashlib
parents=[p for p in Path('/kaggle/input').rglob('checkpoint.pt') if (p.parent/'config.json').is_file()]
if len(parents)!=1: raise RuntimeError(f'Expected one own video checkpoint, found {len(parents)}')
checkpoint=parents[0]
parent=checkpoint.parent
expected=json.loads((parent/'config.json').read_text())
if expected.get('format')!='kani-video-v1' or expected.get('external_pretrained_weights') is not False:
    raise RuntimeError('Unexpected video parent')
indices=list(Path('/kaggle/input').rglob('index.jsonl'))
matches=[p for p in indices if hashlib.sha256(p.read_bytes()).hexdigest()==expected['data_sha256']]
if len(matches)!=1: raise RuntimeError('Cannot identify the unchanged parent training corpus')
data=matches[0].parent
rows=[json.loads(line) for line in matches[0].read_text().splitlines()]
if any(not (data/r['file']).is_file() for r in rows): raise RuntimeError('An attached prepared clip is missing')
out=Path('/kaggle/working/kani-video-bora-resume-v1');out.mkdir(exist_ok=True)
for name in ['dataset-card.md','standardization.md','CODE-LICENSE.txt']:
    if (parent/name).exists(): shutil.copy2(parent/name,out/name)
print(json.dumps(dict(phase='resume_inputs_verified',parent=str(parent),data_rows=len(rows),data_sha256=expected['data_sha256'])),flush=True)
hours=min(7.,8.5-(time.monotonic()-started)/3600)
gpus=min(2,torch.cuda.device_count())
provenance=dict(model='Kani Video Bora continuation',source_kernel=__SOURCE_KERNEL__,
                source_repo='Ami1ne/Bora',source_revision='0dc571b9a014750663ffe20aa159e84223a98e8f',
                own_weights_only=True,external_pretrained_weights=False,target_steps=__TARGET_STEPS__,
                max_training_hours=hours,peak_lr=.00003,source_data_sha256=expected['data_sha256'],released=False)
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps(dict(phase='resuming_training',**provenance)),flush=True)
command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={gpus}','train.py',
         '--resume',str(checkpoint),'--data',str(data),'--out',str(out),'--steps',str(__TARGET_STEPS__),
         '--hours',str(hours),'--lr','.00003']
result=subprocess.run(command,cwd=src)
if result.returncode:
    (out/'failure.json').write_text(json.dumps(dict(state='error',exit_code=result.returncode,released=False)))
    raise SystemExit(result.returncode)
print((out/'status.json').read_text(),flush=True)
'''


DATA = r"""import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

src=Path('/kaggle/working/video-src'); src.mkdir(exist_ok=True)
FILES=__FILES__
for name,value in FILES.items(): (src/name).write_text(value)
missing=[package for module,package in [('PIL','pillow'),('requests','requests'),('safetensors','safetensors')] if importlib.util.find_spec(module) is None]
if missing: subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True)
if not shutil.which('ffmpeg'):
    subprocess.run([sys.executable,'-m','pip','install','-q','imageio-ffmpeg'],check=True)
    import imageio_ffmpeg
    (src/'ffmpeg').symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ['PATH']=str(src)+os.pathsep+os.environ['PATH']
subprocess.run([sys.executable,'-m','unittest','test_video','-v'],cwd=src,check=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
configs=[p for p in Path('/kaggle/input').rglob('config.json') if (p.parent/'checkpoint.pt').is_file()]
if len(configs)!=1: raise RuntimeError(f'Expected one own video run, found {len(configs)}')
expected=json.loads(configs[0].read_text())
if expected.get('format')!='kani-video-v1' or expected.get('external_pretrained_weights') is not False: raise RuntimeError('Unexpected video parent')
matches=[p for p in Path('/kaggle/input').rglob('index.jsonl') if hashlib.sha256(p.read_bytes()).hexdigest()==expected['data_sha256']]
if len(matches)!=1: raise RuntimeError('Cannot identify the parent training corpus')
print(json.dumps(dict(phase='grow_inputs_verified',parent=str(matches[0].parent),train_cap=__TRAIN_CAP__)),flush=True)
subprocess.run([sys.executable,'-u','grow_data.py','--parent',str(matches[0].parent),'--out','/kaggle/working/video-data-v2',
                '--train','__TRAIN_CAP__','--hours','6'],cwd=src,check=True)
"""


CHAIN = r"""
import hashlib
parents=[p for p in Path('/kaggle/input').rglob('checkpoint.pt') if (p.parent/'config.json').is_file()]
if len(parents)!=1: raise RuntimeError(f'Expected one own video checkpoint, found {len(parents)}')
checkpoint=parents[0]; parent=checkpoint.parent
expected=json.loads((parent/'config.json').read_text())
if expected.get('format')!='kani-video-v1' or expected.get('external_pretrained_weights') is not False:
    raise RuntimeError('Unexpected video parent')
begin=int(torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)['step'])
NEW_DATA=__NEW_DATA__
def manifest_of(p): return json.loads((p.parent/'manifest.json').read_text())
indices=[p for p in Path('/kaggle/input').rglob('index.jsonl') if (p.parent/'manifest.json').is_file()]
if NEW_DATA: matches=[p for p in indices if manifest_of(p).get('parent_index_sha256')==expected['data_sha256']]
else: matches=[p for p in indices if hashlib.sha256(p.read_bytes()).hexdigest()==expected['data_sha256']]
if len(matches)!=1: raise RuntimeError(f'Expected one matching corpus, found {len(matches)}')
data=matches[0].parent
rows=[json.loads(line) for line in matches[0].read_text().splitlines()]
if any(not (data/r['file']).is_file() for r in rows): raise RuntimeError('An attached prepared clip is missing')
out=Path('/kaggle/working/__OUT__'); out.mkdir(exist_ok=True)
for name in ['dataset-card.md','standardization.md','CODE-LICENSE.txt']:
    for folder in (parent,data):
        if (folder/name).exists() and not (out/name).exists(): shutil.copy2(folder/name,out/name)
print(json.dumps(dict(phase='chain_inputs_verified',parent=str(parent),begin=begin,data=str(data),data_rows=len(rows),
                      train_rows=sum(r['split']=='train' for r in rows),new_data=NEW_DATA)),flush=True)
subprocess.run([sys.executable,'-u','bench.py','--out',str(out/'bench.json')],cwd=src,check=True)
bench=json.loads((out/'bench.json').read_text())
gpus=min(2,torch.cuda.device_count())
def settings(choice):
    accumulate=max(1,__EFFECTIVE__//(gpus*choice['batch']))
    args=['--precision',choice['precision'],'--batch',str(choice['batch']),'--accumulate',str(accumulate)]
    return (args+([] if choice['checkpointing'] else ['--no-checkpointing'])), choice['seconds_per_video']*choice['batch']*accumulate*1.15
args,seconds=settings(bench['chosen'])
hours=min(7.,8.5-(time.monotonic()-started)/3600)
target=begin+max(500,int(hours*3600*.85/seconds))
provenance=dict(model='Kani Video Bora continuation',source_kernels=__SOURCES__,source_repo='Ami1ne/Bora',
                source_revision='0dc571b9a014750663ffe20aa159e84223a98e8f',own_weights_only=True,external_pretrained_weights=False,
                resume_step=begin,target_steps=target,max_training_hours=hours,peak_lr=__LR__,new_data=NEW_DATA,
                setting=bench['chosen'],released=False)
(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps(dict(phase='resuming_training',**provenance)),flush=True)
def train(args,resume,new_data,hours):
    command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={gpus}','train.py',
             '--resume',str(resume),'--data',str(data),'--out',str(out),'--steps',str(target),'--hours',str(hours),
             '--lr',str(__LR__),*args]+(['--new-data'] if new_data else [])
    return subprocess.run(command,cwd=src).returncode
code=train(args,checkpoint,NEW_DATA,hours)
if code and bench['chosen']['precision']=='fp16':
    # float16 failed (overflow or other); continue the same phase in float32 from the newest good save.
    own=out/'checkpoint.pt'
    hours=min(7.,8.5-(time.monotonic()-started)/3600)-.4
    (out/'fp16-failure.json').write_text(json.dumps(dict(exit_code=code,own_checkpoint=own.is_file(),hours_left=hours)))
    print(json.dumps(dict(phase='fp16_failed_retrying_fp32',exit_code=code,hours=hours)),flush=True)
    if hours>.5:
        args,_=settings(bench['fallback'])
        code=train(args,own if own.is_file() else checkpoint,NEW_DATA and not own.is_file(),hours)
if code:
    (out/'failure.json').write_text(json.dumps(dict(state='error',exit_code=code,released=False)))
    raise SystemExit(code)
print((out/'status.json').read_text(),flush=True)
"""


def write_kernel(folder, source, slug, title, gpu, sources):
    ast.parse(source)
    out=HERE/folder; out.mkdir(exist_ok=True)
    (out/'kernel.py').write_text(source)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id='keluscorp/'+slug,title=title,code_file='kernel.py',
            language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_tpu=False,enable_internet=True,
            dataset_sources=[],kernel_sources=sources,competition_sources=[]),indent=2)+'\n')
    print(f'Built {out}: {len(source):,} bytes')


def source_files():
    files={name:(HERE/name).read_text() for name in ['data.py','model.py','train.py','sample.py','test_video.py','grow_data.py','bench.py']}
    files['kani_pixels_v3.py']=(ROOT/'kaggle/kani_pixels_v3.py').read_text()
    files['APACHE-2.0.txt']=(ROOT/'LICENSE').read_text()
    return files


def build_data(parent, train_cap, slug):
    # CPU-only: no GPU quota. Slug and title must agree or Kaggle renames the kernel.
    source=DATA.replace('__FILES__',repr(source_files())).replace('__TRAIN_CAP__',str(int(train_cap)))
    write_kernel('data_kernel',source,slug,slug_title(slug),False,[parent])


def build_chain(sources, slug, new_data, lr, effective=8):
    template=TEMPLATE[:TEMPLATE.index('# Exercise full video')]+CHAIN
    source=(template.replace('__FILES__',repr(source_files())).replace('__NEW_DATA__',str(bool(new_data)))
            .replace('__OUT__',slug).replace('__SOURCES__',repr(sources)).replace('__LR__',repr(float(lr)))
            .replace('__EFFECTIVE__',str(int(effective))))
    write_kernel('chain_kernel',source,slug,slug_title(slug),True,sources)


def slug_title(slug):
    # 'kani-video-bora-data-v2' -> 'Kani Video Bora Data v2' (Kaggle derives the slug back from the title)
    return ' '.join(w if w[:1]=='v' and w[1:].isdigit() else w.capitalize() for w in slug.split('-'))


def build(resume_from=None, target_steps=18000):
    files={name:(HERE/name).read_text() for name in ['data.py','model.py','train.py','sample.py','test_video.py']}
    files['kani_pixels_v3.py']=(ROOT/'kaggle/kani_pixels_v3.py').read_text()
    files['APACHE-2.0.txt']=(ROOT/'LICENSE').read_text()
    template=TEMPLATE if not resume_from else TEMPLATE[:TEMPLATE.index('# Exercise full video')] + RESUME
    source=template.replace('__FILES__',repr(files))
    if resume_from:
        source=source.replace('__SOURCE_KERNEL__',repr(resume_from)).replace('__TARGET_STEPS__',str(int(target_steps)))
    ast.parse(source)
    out=HERE/('resume_kernel' if resume_from else 'kernel'); out.mkdir(exist_ok=True)
    (out/'kernel.py').write_text(source)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id='keluscorp/kani-video-bora-resume-v1' if resume_from else 'keluscorp/kani-video-bora-v1',
            title='Kani Video Bora Continue v1' if resume_from else 'Kani Video Bora v1',code_file='kernel.py',
            language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[],kernel_sources=[resume_from] if resume_from else [],competition_sources=[]),indent=2)+'\n')
    print(f'Built {out}: {len(source):,} bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume-from');p.add_argument('--target-steps',type=int,default=18000)
    p.add_argument('--grow-data-from',help='CPU kernel: grow the training split of this run\'s corpus')
    p.add_argument('--train-cap',type=int,default=1500)
    p.add_argument('--chain',nargs='+',help='GPU kernel: continue from these kernels\' checkpoint and corpus')
    p.add_argument('--new-data',action='store_true');p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--slug')
    a=p.parse_args()
    if a.grow_data_from: build_data(a.grow_data_from,a.train_cap,a.slug or 'kani-video-bora-data-v2')
    elif a.chain: build_chain(a.chain,a.slug or 'kani-video-bora-grow-v1',a.new_data,a.lr)
    else: build(a.resume_from,a.target_steps)
