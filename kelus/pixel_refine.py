"""Bounded local refinement of existing pixel weights on new object crops."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import mlx.core as mx
import numpy as np

from .gpu import AdamW, limit_memory
from .pixel_dit import SIZE, flow_loss, positions, sample, save, to_png


def partition(data, count):
    splits=json.loads((data/'splits.json').read_text())
    if len(splits)!=count or any(s not in ('train','validation') for s in splits):
        raise ValueError('Invalid image split assignments')
    train=np.flatnonzero(np.array(splits)=='train')
    validation=np.flatnonzero(np.array(splits)=='validation')
    if len(train)<100 or len(validation)<16:
        raise ValueError('Need at least 100 training and 16 unseen validation images')
    return train,validation


def write(path,value):
    temp=path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def refine(args):
    parent,data,run=map(Path,(args.parent,args.data,args.run))
    if run.resolve()==parent.resolve() or run.exists():
        raise ValueError('Choose a new candidate directory; preserve the parent')
    config=json.loads((parent/'config.json').read_text())
    manifest=json.loads((data/'manifest.json').read_text())
    if config['subjects']!=manifest['subjects']:
        raise ValueError('Subject order must match the trained parent')
    images=np.load(data/'images.npy',mmap_mode='r')
    labels=np.load(data/'labels.npy').astype(np.int32)
    if images.shape!=(len(labels),SIZE,SIZE,3) or images.dtype!=np.uint8:
        raise ValueError('Expected matching uint8 64x64 RGB images and labels')
    if labels.min()<0 or labels.max()>=config['classes']:
        raise ValueError('Label outside the parent vocabulary')
    train,validation=partition(data,len(images))
    rows=[json.loads(line) for line in (data/'sources.jsonl').read_text().splitlines()]
    if len(rows)!=len(images) or any(r['split']!=s for r,s in zip(rows,json.loads((data/'splits.json').read_text()))):
        raise ValueError('Attribution and array splits differ')
    if len({r['image_id'] for r in rows})!=len(rows) or len({r['pixels_sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate source images or pixel arrays')
    with (parent/'latest.npz').open('rb') as stream:
        parent_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    lock=(parent.parent/'pixel-gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    limit_memory(args.memory_gb)
    run.mkdir(parents=True)
    with np.load(parent/'latest.npz',allow_pickle=False) as archive:
        params={k[2:]:mx.array(archive[k]) for k in archive.files if k.startswith('p.')}
        ema={k[4:]:mx.array(archive[k]) for k in archive.files if k.startswith('ema.')}
        opt=AdamW(params,weight_decay=0.0)
        for name in params:
            opt.m[name]=mx.array(archive['adam.m.'+name]);opt.v[name]=mx.array(archive['adam.v.'+name])
    opt.step_count=config['adam_steps']
    base_step=config['step'];step=base_step
    config={**config,'data':str(data.resolve()),'parent_sha256':parent_hash,'parent_step':base_step}
    rng=np.random.default_rng(2050)
    held=np.random.default_rng(2051).permutation(validation)[:64]
    pos=positions(config['width']);heads=config['heads'];null=config['classes']
    fn=mx.compile(lambda p,x,l,t,n:mx.value_and_grad(flow_loss)(p,x,l,t,n,heads,pos))

    def validate(weights):
        fixed=np.random.default_rng(2052);loss=0.;count=0
        for start in range(0,len(held),args.batch):
            index=held[start:start+args.batch]
            x=images[index].astype(np.float32)/127.5-1
            t=fixed.uniform(.05,.95,len(index)).astype(np.float32)
            n=fixed.normal(size=x.shape).astype(np.float32)
            value=flow_loss(weights,mx.array(x),mx.array(labels[index]),mx.array(t),mx.array(n),heads,pos)
            loss+=float(value)*len(index);count+=len(index)
        return loss/count

    def keep_best(value):
        folder=run/'best';folder.mkdir(exist_ok=True)
        temp=folder/'latest.tmp.npz'
        np.savez(temp,**{'ema.'+k:np.array(v) for k,v in ema.items()});temp.replace(folder/'latest.npz')
        write(folder/'config.json',{**config,'step':step,'validation_loss':value,'release_approved':False,'inference_only':True})

    initial=validate(ema);best=initial;stale=0;interrupted=False
    def stop(*_):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    picks=[config['subjects'].index(s) for s in ('Cat','Dog','Car','Apple') if s in config['subjects']]
    to_png(sample(ema,picks,heads,pos,steps=20,guidance=2,seed=2053,null=null),run/'before.png',columns=4,scale=3)
    keep_best(initial)
    write(run/'recipe.json',{'parent':str(parent.resolve()),'parent_sha256':parent_hash,'parent_step':base_step,
        'train_images':len(train),'validation_images':len(validation),'evaluated_validation_images':len(held),
        'target_additional_steps':args.steps,'max_seconds':args.max_seconds,'batch':args.batch,'lr':args.lr,
        'ema':.99,'seed':2050,'validation_seed':2052,'dataset':manifest,'release_approved':False})
    started=time.monotonic();latest_loss=None;current=initial;reason='step target'
    log=(run/'metrics.jsonl').open('a')
    def status(state):
        write(run/'status.json',{'state':state,'pid':os.getpid(),'model':'Kani Pixels object-crop refinement',
            'step':step,'additional_step':step-base_step,'total_steps':base_step+args.steps,
            'train_loss':latest_loss,'validation_loss':current,'best_validation_loss':best,'baseline_validation_loss':initial,
            'elapsed_seconds':round(time.monotonic()-started,1),'reason':reason,'release_approved':False})
    status('running')
    try:
        for additional in range(1,args.steps+1):
            index=rng.choice(train,args.batch,replace=True)
            x=images[index].astype(np.float32)/127.5-1
            # Apply flips with one mask so image/label alignment is preserved.
            flip=rng.random(args.batch)<.5;x[flip]=x[flip,:,::-1]
            l=labels[index].copy();l[rng.random(args.batch)<.1]=null
            t=(1/(1+np.exp(-rng.normal(size=args.batch)))).astype(np.float32)
            n=rng.normal(size=x.shape).astype(np.float32)
            loss,grads=fn(params,mx.array(x),mx.array(l),mx.array(t),mx.array(n))
            latest_loss=float(loss)
            if not np.isfinite(latest_loss):raise FloatingPointError('Nonfinite image training loss')
            params,_=opt.update(params,grads,args.lr)
            ema={k:.99*ema[k]+.01*params[k] for k in params}
            mx.eval(params,ema,opt.m,opt.v)
            step=base_step+additional
            expired=time.monotonic()-started>=args.max_seconds
            if additional==1 or additional%25==0:status('running')
            if additional%100==0 or additional==args.steps or expired or interrupted:
                current=validate(ema)
                if not np.isfinite(current):raise FloatingPointError('Nonfinite validation loss')
                if current<best-.0001:
                    best=current;stale=0;keep_best(current)
                else:stale+=1
                save(run,params,ema,opt,step,config,{'loss':latest_loss,'rng_state':rng.bit_generator.state})
                record={'step':step,'additional_step':additional,'train_loss':latest_loss,'validation_loss':current,'best_validation_loss':best}
                log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
                status('running')
                if expired or interrupted or stale>=6:
                    reason='time budget' if expired else ('interrupted' if interrupted else 'validation patience');break
        to_png(sample(ema,picks,heads,pos,steps=20,guidance=2,seed=2053,null=null),run/'after-latest.png',columns=4,scale=3)
        status('stopped' if interrupted else 'complete')
    except Exception as error:
        reason=str(error);status('failed');raise
    finally:
        log.close();lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',default='training-runs/kani-pixels-v2-extended')
    parser.add_argument('--data',default='data/pixels-object-crops-v1')
    parser.add_argument('--run',default='training-runs/kani-pixels-object-crops-v1')
    parser.add_argument('--steps',type=int,default=2400)
    parser.add_argument('--max-seconds',type=int,default=1800)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--lr',type=float,default=0.00003)
    parser.add_argument('--memory-gb',type=float,default=4)
    refine(parser.parse_args())
