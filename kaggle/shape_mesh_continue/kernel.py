"""Continue our own geometry model; retain licensed STL sources on Kaggle only."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

root=Path('/kaggle/working')
status=root/'mesh-run-status.json'
def write(state,**extra):
    status.write_text(json.dumps({'state':state,'release_approved':False,**extra},indent=2)+'\n')
try:
    write('installing dependencies')
    packages=[pkg for mod,pkg in [('onnx','onnx'),('trimesh','trimesh>=4.5'),('skimage','scikit-image'),('rtree','rtree')] if importlib.util.find_spec(mod) is None]
    if packages: subprocess.run([sys.executable,'-m','pip','install','--quiet',*packages],check=True,timeout=240)
    inputs=Path('/kaggle/input')
    code=next(inputs.rglob('mesh-continue-settings.json')).parent
    data=next(p for p in inputs.rglob('validated.jsonl') if (p.parent/'shape3-settings.json').exists()).parent
    parents=[p for p in inputs.rglob('best.pt') if (p.parent/'vocabulary.json').exists()]
    if len(parents)!=1: raise ValueError('Expected exactly one prior mesh checkpoint')
    parent=parents[0]
    source=root/'mesh-src';(source/'kelus').mkdir(parents=True,exist_ok=True);(source/'kaggle').mkdir(exist_ok=True)
    for pkg in ('kelus','kaggle'):(source/pkg/'__init__.py').write_text('')
    shutil.copy(code/'shape3.py',source/'kelus/shape3.py')
    shutil.copy(code/'shape3_train.py',source/'kaggle/shape3_train.py')
    env={**os.environ,'PYTHONPATH':str(source),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4'}
    rows=[json.loads(x) for x in (data/'validated.jsonl').read_text().splitlines() if x.strip()]
    if len(rows)<12 or any(r['license']['slug'] not in ('by','cc0') for r in rows):raise ValueError('Insufficient licensed geometry')
    # Derive exactly the same author split as the parent before selecting STL resampling targets.
    sys.path.insert(0,str(source))
    from kaggle.shape3_train import split_assets
    train,validation=split_assets(rows)
    train_ids={r['uid'] for r in train}
    working=root/'geometry-data';working.mkdir(exist_ok=True)
    for row in rows:shutil.copy(data/row['samples'],working/row['samples'])
    stls=root/'licensed-stl';stls.mkdir(exist_ok=True)
    audit=[];start=time.monotonic();resampled=0
    for row in rows:
        if time.monotonic()-start>600:break
        write('fetching licensed geometry',completed=len(audit),total=len(rows),stl_resampled=resampled)
        glb=root/(row['uid']+'.glb');target=stls/(row['uid']+'.stl')
        entry={'uid':row['uid'],'name':row['asset_name'],'author':row['author'],'license':row['license'],'source_url':row['source_url'],'download_url':row['download_url']}
        try:
            subprocess.run(['curl','--fail','--location','--silent','--show-error','--max-time','45','--max-filesize','67108864',row['download_url'],'-o',str(glb)],check=True,timeout=50)
            digest=hashlib.sha256(glb.read_bytes()).hexdigest()
            if digest!=row['asset_sha256']:raise ValueError('Source checksum differs from approved manifest')
            import trimesh
            mesh=trimesh.load(glb,force='scene').to_mesh()
            mesh.merge_vertices(merge_tex=True,merge_norm=True)
            mesh.update_faces(mesh.unique_faces());mesh.update_faces(mesh.nondegenerate_faces());mesh.remove_unreferenced_vertices()
            trimesh.repair.fix_normals(mesh,multibody=True)
            if not mesh.is_volume:raise ValueError('Invalid solid mesh')
            mesh.export(target)
            entry.update(stl_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),faces=len(mesh.faces),state='stl exported')
            if row['uid'] in train_ids and resampled<3:
                # Rebuild supervision from the STL itself; validation samples stay identical to the parent.
                subprocess.run([sys.executable,str(code/'resample_stl.py'),str(target),str(working/row['samples'])],env=env,check=True,timeout=180)
                entry['state']='trained supervision rebuilt from STL';resampled+=1
        except Exception as exc:entry['error']=str(exc)
        finally:glb.unlink(missing_ok=True)
        audit.append(entry)
        (stls/'attribution.json').write_text(json.dumps(audit,indent=2)+'\n')
        print(json.dumps(entry),flush=True)
    (working/'validated.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write('training',stl_resampled=resampled,train_assets=len(train),validation_assets=len(validation))
    subprocess.run([sys.executable,'-m','kaggle.shape3_train','--parent',str(parent),'--root',str(working),'--out',str(root/'shape-mesh-candidate'),'--device','cuda','--steps','12000','--max-seconds','3600','--save-every','500'],cwd=source,env=env,check=True)
    write('complete',stl_resampled=resampled,note='Review held-out geometry and meshes before release.')
except Exception:
    write('failed',traceback=traceback.format_exc());raise
