import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from data import CLUSTERS, GROUPS, LICENSES, Videos, decode, plan, source_key, split_for
from model import VideoUNet, Temporal, loss, sample
from sample import save_video
from train import resume_compatible, learning_rate
from grow_data import heldout_digest, new_train_rows

torch.set_num_threads(1)


def tiny_config():
    return dict(size=8,frames=4,fps=8,clusters=CLUSTERS,channels=32,mults=[1],blocks=1,attention=[],dropout=0.)


def fixture_corpus(root, per_split=1, seed0=0):
    rows=[]
    for group in CLUSTERS:
        for split in ('train','validation','test'):
            for _ in range(per_split):
                seed=seed0+len(rows)+1
                pixels=np.random.default_rng(seed).integers(0,256,(8,8,8,3),dtype=np.uint8)
                name=f'{seed}.npy'; np.save(root/name,pixels,allow_pickle=False)
                rows.append(dict(file=name,cluster=group,split=split,source_key=str(seed),image_hash=hashlib.sha256(pixels.tobytes()).hexdigest()))
    return rows


def write_corpus(root, rows, **extra):
    index=''.join(json.dumps(row)+'\n' for row in rows)
    (root/'index.jsonl').write_text(index)
    (root/'manifest.json').write_text(json.dumps(dict(size=8,frames=4,fps=8,clusters=CLUSTERS,index_sha256=hashlib.sha256(index.encode()).hexdigest(),**extra)))
    return hashlib.sha256(index.encode()).hexdigest()


def run_train(root, out, *extra):
    command=[sys.executable,str(Path(__file__).with_name('train.py')),'--data',str(root),'--out',str(out),'--hours','.1',
             '--channels','32','--size','8','--frames','4','--accumulate','1','--smoke',*extra]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    return subprocess.run(command,capture_output=True,text=True,env=env,timeout=200)


class VideoTests(unittest.TestCase):
    def test_source_split_and_balanced_metadata(self):
        rows=[]
        for group,words in GROUPS.items():
            for i in range(150):
                for window in range(2):
                    rows.append(dict(std_path=f'clips_256/shard_00000/{group}-{i}-{window}.mp4',source='pexels',license=LICENSES['pexels'],
                                     category=words.split()[0],source_file=f'{group}-{i}.mp4',std_frames='37',std_width='256',std_height='256',std_fps='8'))
        chosen=plan(rows,train=4,held=2)
        self.assertEqual(len(chosen),len(CLUSTERS)*8)
        for a in ('train','validation','test'):
            for b in ('train','validation','test'):
                if a!=b:
                    self.assertFalse({r['source_key'] for r in chosen if r['split']==a}&{r['source_key'] for r in chosen if r['split']==b})
        damaged=[dict(rows[0],license='unknown')]
        with self.assertRaises(ValueError): plan(damaged,1,1)

    def test_temporal_layer_depends_on_neighbors_and_order(self):
        torch.manual_seed(8)
        layer=Temporal(32)
        torch.nn.init.normal_(layer.out.weight,std=.1)
        x=torch.randn(4,32,4,4)
        y=layer(x,1,4)
        changed=x.clone(); changed[1]+=1
        self.assertGreater(float((layer(changed,1,4)[0]-y[0]).abs().max().detach()),1e-5)
        reversed_result=layer(x.flip(0),1,4).flip(0)
        self.assertFalse(torch.allclose(y,reversed_result))
        y.square().mean().backward()
        self.assertGreater(float(layer.motion.weight.grad.abs().sum()),0)

    def test_diffusion_backward_and_reproducible_video_sampler(self):
        torch.manual_seed(12)
        net=VideoUNet(tiny_config())
        optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
        x=torch.randn(1,3,4,8,8)
        for _ in range(2):
            optimizer.zero_grad(); value=loss(net,x,torch.tensor([1])); self.assertTrue(torch.isfinite(value)); value.backward(); optimizer.step()
        self.assertGreater(float(net.temporal['mid0'].out.weight.grad.abs().sum()),0)
        a=sample(net,1,steps=2,seed=82); b=sample(net,1,steps=2,seed=82)
        self.assertTrue(torch.equal(a,b)); self.assertEqual(tuple(a.shape),(1,3,4,8,8))
        self.assertTrue(torch.isfinite(a).all())

    def test_video_codec_and_contiguous_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            values=np.zeros((37,8,8,3),np.uint8)
            for i in range(37): values[i,:,i%8]=255; values[i,:,:,1]=i*5
            clip=torch.from_numpy(values).permute(3,0,1,2)[None].float()/127.5-1
            save_video(clip,root/'fixture.mp4')
            decoded=decode(root/'fixture.mp4',size=8)
            self.assertEqual(decoded.shape,values.shape)
            self.assertLess(float(np.abs(decoded.astype(float)-values).mean()),18)
            np.save(root/'fixture.npy',values,allow_pickle=False)
            corpus=Videos(root,[dict(file='fixture.npy',cluster=CLUSTERS[0])],frames=16)
            x,y=corpus[0]
            self.assertEqual(y,0)
            np.testing.assert_allclose((x[1,:,0,0].numpy()+1)*127.5,values[10:26,0,0,1],atol=.01)

    def test_complete_cpu_training_saving_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); rows=[]
            for group in CLUSTERS:
                for split in ('train','validation','test'):
                    seed=len(rows)+1
                    pixels=np.random.default_rng(seed).integers(0,256,(8,8,8,3),dtype=np.uint8)
                    name=f'{seed}.npy'; np.save(root/name,pixels,allow_pickle=False)
                    rows.append(dict(file=name,cluster=group,split=split,source_key=str(seed),image_hash=hashlib.sha256(pixels.tobytes()).hexdigest()))
            index=''.join(json.dumps(row)+'\n' for row in rows)
            (root/'index.jsonl').write_text(index)
            (root/'manifest.json').write_text(json.dumps(dict(size=8,frames=4,fps=8,clusters=CLUSTERS,index_sha256=hashlib.sha256(index.encode()).hexdigest())))
            command=[sys.executable,str(Path(__file__).with_name('train.py')),'--data',str(root),'--out',str(root/'out'),
                     '--steps','2','--hours','.1','--channels','32','--size','8','--frames','4','--accumulate','1','--smoke']
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
            result=subprocess.run(command,capture_output=True,text=True,env=env,timeout=100)
            self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr[-4000:])
            self.assertEqual(json.loads((root/'out/status.json').read_text())['state'],'complete')
            self.assertTrue((root/'out/checkpoint.pt').exists()); self.assertTrue((root/'out/best.safetensors').exists())
            report=json.loads((root/'out/evaluation.json').read_text())
            self.assertEqual(len(report['generated']),12); self.assertFalse(report['released'])
            # Force a phase without a new best, proving the parent's best survives.
            saved=torch.load(root/'out/checkpoint.pt',weights_only=False,map_location='cpu')
            saved['best_validation_loss']=0.
            torch.save(saved,root/'out/checkpoint.pt')
            parent_best=hashlib.sha256((root/'out/best.safetensors').read_bytes()).hexdigest()
            resume=[sys.executable,str(Path(__file__).with_name('train.py')),'--data',str(root),'--out',str(root/'resumed'),
                    '--steps','4','--resume',str(root/'out/checkpoint.pt'),'--lr','.00003','--hours','.1','--channels','32',
                    '--size','8','--frames','4','--accumulate','1','--smoke']
            result=subprocess.run(resume,capture_output=True,text=True,env=env,timeout=100)
            self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr[-4000:])
            state=json.loads((root/'resumed/status.json').read_text())
            self.assertEqual(state['step'],4)
            schedule=json.loads((root/'resumed/schedule.json').read_text())
            self.assertEqual(schedule['phase_start'],2); self.assertEqual(schedule['additional_steps'],2)
            self.assertTrue((root/'resumed/best.safetensors').exists())
            self.assertEqual(hashlib.sha256((root/'resumed/best.safetensors').read_bytes()).hexdigest(),parent_best)
            saved=torch.load(root/'resumed/checkpoint.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['step'],4)
            self.assertEqual(saved['optimizer']['state'][0]['step'].item(),4)

    def test_resume_accepts_schedule_extension_but_rejects_architecture_changes(self):
        before=dict(steps=6000,channels=128,data_sha256='same',frames=16)
        self.assertTrue(resume_compatible(before,dict(before,steps=18000)))
        self.assertFalse(resume_compatible(before,dict(before,channels=96)))
        self.assertFalse(resume_compatible(before,dict(before,data_sha256='other')))
        self.assertFalse(resume_compatible(before,dict(before,frames=8)))
        self.assertAlmostEqual(learning_rate(18000,6000,18000,3e-5),3e-6)
        self.assertGreater(learning_rate(6200,6000,18000,3e-5),2.9e-5)
        self.assertLess(learning_rate(6001,6000,18000,3e-5),2e-7)


    def test_bigger_fill_plan_is_a_superset_with_the_same_heldout(self):
        rows=[]
        for group,words in GROUPS.items():
            for i in range(150):
                for window in range(3):
                    rows.append(dict(std_path=f'clips_256/shard_00000/{group}-{i}-{window}.mp4',source='pexels',license=LICENSES['pexels'],
                                     category=words.split()[0],source_file=f'{group}-{i}.mp4',std_frames='37',std_width='256',std_height='256',std_fps='8'))
        small=plan(rows,train=4,held=2)
        with self.assertRaises(ValueError): plan(rows,train=500,held=2)
        big=plan(rows,train=500,held=2,fill=True)
        pick=lambda chosen,split: [r['std_path'] for r in chosen if r['split']==split]
        self.assertTrue(set(pick(small,'train'))<set(pick(big,'train')))
        for split in ('validation','test'): self.assertEqual(pick(small,split),pick(big,split))
        parent=[dict(r,image_hash=r['std_path']) for r in small]
        added=new_train_rows(rows,parent,500,2)
        self.assertEqual(len(added),len(pick(big,'train'))-len(pick(small,'train')))
        self.assertFalse({r['std_path'] for r in added}&{r['std_path'] for r in parent})
        moved=[dict(r,std_path=r['std_path'].replace('.mp4','x.mp4')) if r['split']=='test' else r for r in parent]
        with self.assertRaises(RuntimeError): new_train_rows(rows,moved,500,2)

    def test_resume_onto_grown_data_in_float16_keeps_heldout_fixed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); rows=fixture_corpus(root)
            parent_digest=write_corpus(root,rows)
            result=run_train(root,root/'out','--steps','2')
            self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr[-4000:])
            grown=root/'grown'; grown.mkdir()
            extra=[r for r in fixture_corpus(grown,seed0=10_000) if r['split']=='train']
            for r in rows: (grown/r['file']).write_bytes((root/r['file']).read_bytes())
            write_corpus(grown,rows+extra,parent_index_sha256=parent_digest,parent_heldout_sha256=heldout_digest(rows))
            result=run_train(grown,root/'plain','--steps','4','--resume',str(root/'out/checkpoint.pt'))
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Resume architecture/data mismatch',result.stderr)
            result=run_train(grown,root/'grown-out','--steps','4','--resume',str(root/'out/checkpoint.pt'),'--new-data',
                             '--precision','fp16','--batch','2','--no-checkpointing')
            self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr[-4000:])
            schedule=json.loads((root/'grown-out/schedule.json').read_text())
            self.assertEqual((schedule['phase_start'],schedule['autocast'],schedule['batch_per_gpu'],schedule['new_data']),(2,'float16',2,True))
            saved=torch.load(root/'grown-out/checkpoint.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['step'],4); self.assertIn('scale',saved['scaler'])
            # The grown run's own checkpoint continues on the grown corpus like any resume.
            result=run_train(grown,root/'grown-out','--steps','5','--resume',str(root/'grown-out/checkpoint.pt'))
            self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr[-4000:])
            # A changed validation clip is refused.
            changed=[dict(r,image_hash='0'*64) if r['split']=='validation' and r['cluster']==CLUSTERS[0] else r for r in rows+extra]
            write_corpus(grown,changed,parent_index_sha256=parent_digest,parent_heldout_sha256=heldout_digest(rows))
            result=run_train(grown,root/'bad','--steps','4','--resume',str(root/'out/checkpoint.pt'),'--new-data')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('identical validation/test clips',result.stderr)

if __name__=='__main__': unittest.main()
