"""Train RGB video diffusion from scratch, with held-source evaluation and resumable saves."""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Try --smoke on a CPU first. It runs a tiny model on fixture clips and catches data and shape errors before you
#   spend GPU hours.
# - Kaggle sessions stop after about 12 hours. Keep --hours below that, attach the previous output, and pass --resume.
#   With --new-data you can resume onto a grown corpus while keeping the same validation and test clips.
# - On T4 GPUs, --precision fp16 is much faster than fp32 (weights stay float32, with loss scaling). Activation
#   checkpointing saves memory but recomputes work; our fastest setting that fit was fp16 with a small batch and --no-
#   checkpointing.
# - Validation and test clips are chosen by a hash of the source video, so near-identical shots never sit on both
#   sides of the split. Keep that rule if you add your own videos.
# - Check that the conditioning works. Our test also scores each clip with a wrong category; when the wrong-label loss
#   is almost the same as the right one, the model is ignoring the label.
# - Sample with several guidance values (sample.py --guidance) and compare. Guidance 3 gave less speckle and flicker
#   than 2 for our model.

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from safetensors.torch import save_file, load_file

from data import CLUSTERS, Videos
from model import VideoUNet, loss, sample
from sample import save_video
from grow_data import heldout_digest


def finite(value):
    if not math.isfinite(float(value.detach())):
        raise RuntimeError('Nonfinite diffusion loss; last checkpoint retained')


def resume_compatible(previous, current, ignore=()):
    # A longer optimizer schedule does not change the trained architecture/data.
    skip={'steps',*ignore}
    return {k:v for k,v in previous.items() if k not in skip} == {k:v for k,v in current.items() if k not in skip}


def grown_from(saved, manifest, rows, config):
    # Grown data keeps the architecture and extends the checkpoint's own corpus with identical validation/test clips.
    return (resume_compatible(saved['config'],config,ignore=('data_sha256',)) and
            manifest.get('parent_index_sha256')==saved['data_sha256'] and
            heldout_digest(rows)==manifest.get('parent_heldout_sha256'))


def learning_rate(step, phase_start, target, peak):
    phase_step=step-phase_start
    length=target-phase_start
    return peak*min(phase_step/min(200,length),1)*(.1+.9*(1+math.cos(math.pi*phase_step/length))/2)


def balanced(rows, per_cluster=4):
    result = []
    for name in CLUSTERS:
        selected = [row for row in rows if row['cluster'] == name]
        random.Random('eval:' + name).shuffle(selected)
        result.extend(selected[:per_cluster])
    return result


@torch.no_grad()
def evaluate(model, data, rows, device, shuffled=False):
    model.eval()
    corpus = Videos(data, rows, model.frames)
    results = []
    rng = torch.Generator(device=device).manual_seed(372)
    for index, row in enumerate(rows):
        x, label = corpus[index]
        x = x[None].to(device)
        if shuffled:
            label = (label + 1) % len(CLUSTERS)
        sigma = torch.tensor([math.exp(-1.5 + (index % 8) * .5)], device=device)
        noise = torch.randn(x.shape, device=device, generator=rng)
        value = loss(model, x, torch.tensor([label], device=device), sigma, noise)
        finite(value)
        results.append(dict(source_key=row['source_key'], cluster=row['cluster'], loss=float(value)))
    return dict(loss=sum(r['loss'] for r in results)/len(results), n=len(results),
                per_cluster={name: sum(r['loss'] for r in results if r['cluster']==name)/sum(r['cluster']==name for r in results)
                             for name in CLUSTERS if any(r['cluster']==name for r in results)}, samples=results)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=6000); p.add_argument('--hours',type=float,default=7.); p.add_argument('--accumulate',type=int,default=2)
    p.add_argument('--resume',type=Path); p.add_argument('--channels',type=int,default=128); p.add_argument('--frames',type=int,default=16)
    p.add_argument('--size',type=int,default=64); p.add_argument('--eval-every',type=int,default=500)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--batch',type=int,default=1,help='videos per GPU per micro-step')
    p.add_argument('--precision',choices=['fp32','fp16'],default='fp32',help='fp16 = autocast + loss scaling; weights stay float32')
    p.add_argument('--no-checkpointing',action='store_true',help='keep activations instead of recomputing them')
    p.add_argument('--new-data',action='store_true',help='resume onto a grown corpus (same validation/test clips)')
    p.add_argument('--smoke',action='store_true',help='Tiny CPU test fixture only; never a production training setting')
    a=p.parse_args()
    rank,world,local=[int(os.environ.get(key,default)) for key,default in [('RANK',0),('WORLD_SIZE',1),('LOCAL_RANK',0)]]
    device=torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda': torch.cuda.set_device(device)
    if world>1: dist.init_process_group('nccl',device_id=device)
    torch.manual_seed(811); random.seed(811)
    manifest=json.loads((a.data/'manifest.json').read_text())
    index_bytes=(a.data/'index.jsonl').read_bytes()
    digest=hashlib.sha256(index_bytes).hexdigest()
    if digest!=manifest['index_sha256']: raise ValueError('Prepared data index changed')
    if (manifest['size'],manifest['frames'],manifest['fps'],manifest['clusters'])!=(a.size,a.frames,8,CLUSTERS):
        raise ValueError('Data/model contract mismatch')
    rows=[json.loads(line) for line in index_bytes.decode().splitlines()]
    train_rows=[r for r in rows if r['split']=='train']
    validation=balanced([r for r in rows if r['split']=='validation'])
    test=balanced([r for r in rows if r['split']=='test'])
    for key in ('source_key','image_hash'):
        sets=[{r[key] for r in rows if r['split']==s} for s in ('train','validation','test')]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Split leakage: '+key)
    if not train_rows or not validation or not test: raise ValueError('Empty data split')
    config=dict(format='kani-video-v1',size=a.size,frames=a.frames,fps=8,clusters=CLUSTERS,channels=a.channels,
                mults=[1,2,2,4],blocks=2,attention=[16,8],dropout=.1,external_pretrained_weights=False,
                initialization='random: all spatial and temporal weights trained by Kani',conditioning='cluster identity; no text encoder',
                seed=811,precision='float32',data_sha256=digest,steps=a.steps)
    if a.smoke: config.update(mults=[1],blocks=1,attention=[])
    model=VideoUNet(config).to(device)
    model.checkpointing=not a.no_checkpointing
    amp=a.precision=='fp16'
    scaler=torch.amp.GradScaler(device.type,enabled=amp)
    autocast=(lambda: torch.autocast(device.type,dtype=torch.float16)) if amp else nullcontext
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    begin,best=0,float('inf')
    if a.resume:
        saved=torch.load(a.resume,map_location='cpu',weights_only=False)
        if a.new_data:
            if saved['data_sha256']==digest or not grown_from(saved,manifest,rows,config):
                raise ValueError('Grown data must extend the checkpoint corpus with identical validation/test clips')
        elif not resume_compatible(saved['config'],config) or saved['data_sha256']!=digest: raise ValueError('Resume architecture/data mismatch')
        model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema']); optimizer.load_state_dict(saved['optimizer'])
        if amp and saved.get('scaler'): scaler.load_state_dict(saved['scaler'])
        begin,best=saved['step'],saved['best_validation_loss']
        if begin>=a.steps: raise ValueError('Resume checkpoint has already reached the requested target')
        if not (a.resume.parent/'best.safetensors').is_file(): raise ValueError('Resume requires the previous best EMA weights')
        del saved
    wrapped=DDP(model,device_ids=[local]) if world>1 else model
    corpus=Videos(a.data,train_rows,a.frames,augment=True)
    sampler=DistributedSampler(corpus,world,rank,shuffle=True,seed=811) if world>1 else None
    loader=DataLoader(corpus,batch_size=a.batch,drop_last=len(corpus)>=a.batch*world,sampler=sampler,shuffle=sampler is None,num_workers=0 if a.smoke else 2,
                      pin_memory=device.type=='cuda')
    a.out.mkdir(parents=True,exist_ok=True)
    if rank==0:
        (a.out/'config.json').write_text(json.dumps(config,indent=2))
        (a.out/'data-manifest.json').write_text(json.dumps(manifest,indent=2))
        (a.out/'schedule.json').write_text(json.dumps(dict(phase_start=begin,target_steps=a.steps,peak_lr=a.lr,
                additional_steps=a.steps-begin,maximum_training_hours=a.hours,resumed=bool(a.resume),new_data=a.new_data,
                batch_per_gpu=a.batch,accumulate=a.accumulate,effective_batch=world*a.batch*a.accumulate,
                autocast='float16' if amp else None,checkpointing=model.checkpointing),indent=2))
        if a.resume:
            destination=a.out/'best.safetensors'
            if (a.resume.parent/'best.safetensors').resolve()!=destination.resolve():
                shutil.copy2(a.resume.parent/'best.safetensors',destination)
            if (a.resume.parent/'validation.json').exists():
                destination=a.out/'validation.json'
                if (a.resume.parent/'validation.json').resolve()!=destination.resolve():
                    shutil.copy2(a.resume.parent/'validation.json',destination)
        print(json.dumps(dict(phase='model_ready',parameters=sum(p.numel() for p in model.parameters()),world=world,
                              train=len(train_rows),validation=len(validation),effective_batch=world*a.batch*a.accumulate,autocast='float16' if amp else None,
                              resume_step=begin,additional_steps=a.steps-begin,peak_lr=a.lr,**config)),flush=True)
        baseline=evaluate(ema,a.data,validation,device)
        (a.out/'baseline.json').write_text(json.dumps(baseline,indent=2))
    if world>1: dist.barrier()
    epoch,iterator=0,iter(loader)
    skipped,overflow_run=0,0
    started=time.monotonic()

    def save(step,score,improved):
        torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),step=step,
                        config=config,data_sha256=digest,best_validation_loss=best,scaler=scaler.state_dict(),
                        skipped_steps=skipped),a.out/'checkpoint.tmp')
        (a.out/'checkpoint.tmp').replace(a.out/'checkpoint.pt')
        if improved:
            save_file({k:v.detach().cpu().contiguous() for k,v in ema.state_dict().items()},str(a.out/'best.tmp.safetensors'))
            (a.out/'best.tmp.safetensors').replace(a.out/'best.safetensors')
            (a.out/'validation.json').write_text(json.dumps(dict(step=step,**score),indent=2))

    for step in range(begin+1,a.steps+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        lr=learning_rate(step,begin,a.steps,a.lr)
        for group in optimizer.param_groups: group['lr']=lr
        total=0.
        for micro in range(a.accumulate):
            try: x,y=next(iterator)
            except StopIteration:
                epoch+=1
                if sampler: sampler.set_epoch(epoch)
                iterator=iter(loader); x,y=next(iterator)
            x,y=x.to(device),y.to(device)
            y=torch.where(torch.rand(y.shape,device=device)<.15,model.classes,y)
            sync=wrapped.no_sync() if world>1 and micro<a.accumulate-1 else nullcontext()
            with sync:
                with autocast(): value=loss(wrapped,x,y)
                if not amp: finite(value)
                scaler.scale(value/a.accumulate).backward()
            total+=float(value.detach())/a.accumulate
        if amp:
            # Gradients are all-reduced first, so every rank sees the same overflow and skips the same step.
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer); scaler.update()
            overflow=not math.isfinite(float(norm))
            skipped+=overflow; overflow_run=overflow_run+1 if overflow else 0
            if overflow_run>=50: raise RuntimeError('float16 overflow on 50 consecutive steps; last checkpoint retained')
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            decay=min(.999,1-(step+1)**-.7)
            for target,source in zip(ema.parameters(),model.parameters()): target.lerp_(source,1-decay)
            for target,source in zip(ema.buffers(),model.buffers()): target.copy_(source)
        stop=torch.tensor(int(time.monotonic()-started>=a.hours*3600 or step==a.steps),device=device)
        if world>1: dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if rank==0 and (step==begin+1 or step%10==0):
            elapsed=time.monotonic()-started
            status=dict(state='training',step=step,total_steps=a.steps,percent=round(100*step/a.steps,2),loss=total,
                        phase_start=begin,phase_step=step-begin,phase_steps=a.steps-begin,
                        phase_percent=round(100*(step-begin)/(a.steps-begin),2),lr=lr,skipped_steps=skipped,
                        minutes=round(elapsed/60,1),eta_minutes=round(elapsed/max(1,step-begin)*(a.steps-step)/60,1),released=False)
            (a.out/'status.json').write_text(json.dumps(status))
            with (a.out/'progress.jsonl').open('a') as log: log.write(json.dumps(status)+'\n')
            print(json.dumps(status),flush=True)
        if step==begin+1 or step%a.eval_every==0 or int(stop):
            if world>1: dist.barrier()
            if rank==0:
                score=evaluate(ema,a.data,validation,device)
                improved=score['loss']<best; best=min(best,score['loss'])
                save(step,score,improved)
                print(json.dumps(dict(phase='validation',step=step,loss=score['loss'],best=best)),flush=True)
                if step%1000==0 and not a.smoke:
                    name=CLUSTERS[(step//1000-1)%len(CLUSTERS)]
                    preview=sample(ema,CLUSTERS.index(name),steps=24,seed=811)
                    save_video(preview,a.out/f'preview-{step:05}-{name}.mp4')
            if world>1: dist.barrier()
        if int(stop): break
    if rank==0:
        ema.load_state_dict(load_file(str(a.out/'best.safetensors'),device=str(device)))
        held=evaluate(ema,a.data,test,device)
        shuffled=evaluate(ema,a.data,test,device,shuffled=True)
        generated={}
        for label,name in enumerate(CLUSTERS):
            clip=sample(ema,label,steps=2 if a.smoke else 32,seed=811)
            generated[name]=save_video(clip,a.out/f'sample-{name}.mp4')
        report=dict(step=step,test=held,wrong_cluster_test=shuffled,generated=generated,released=False,
                    note='Denoising loss and motion diagnostics are not perceptual video-quality scores. Samples require visual review.')
        (a.out/'evaluation.json').write_text(json.dumps(report,indent=2))
        status=dict(state='complete' if step==a.steps else 'time_limit',step=step,total_steps=a.steps,
                    test_loss=held['loss'],wrong_cluster_loss=shuffled['loss'],released=False)
        (a.out/'status.json').write_text(json.dumps(status)); print(json.dumps(status),flush=True)
    if world>1: dist.barrier(); dist.destroy_process_group()


if __name__=='__main__': main()
