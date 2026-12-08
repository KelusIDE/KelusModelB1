"""Small attributed Open Images object crops; original images never persist."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import ssl
import urllib.request

import certifi
import numpy as np
from PIL import Image

TLS = ssl.create_default_context(cafile=certifi.where())
REJECTED = {
    'c213a7af92f6afa0': 'Dog crop visually ambiguous in manual review',
    'e916dd0b766b2f40': 'House label but interior scene, weak object supervision',
    'a9f2114462511655': 'Horse depiction slipped through annotation filter',
}


def usable_box(box):
    x0,x1,y0,y1=box
    if not 0<=x0<x1<=1 or not 0<=y0<y1<=1:return False
    width,height=x1-x0,y1-y0
    return width*height>=.04 and max(width/height,height/width)<=2


def crop_object(image, box, padding=1.15):
    x0, x1, y0, y1 = box
    if not 0 <= x0 < x1 <= 1 or not 0 <= y0 < y1 <= 1:
        raise ValueError('Invalid normalized box')
    cx, cy = (x0 + x1) * image.width / 2, (y0 + y1) * image.height / 2
    side = min(max((x1-x0)*image.width, (y1-y0)*image.height)*padding, max(image.size))
    # A square can extend beyond the source: reflection avoids a black padding target.
    bounds = (int(cx-side/2), int(cy-side/2), int(cx+side/2), int(cy+side/2))
    left, top, right, bottom = bounds
    pixels = np.asarray(image.convert('RGB'))
    pads = ((max(0,-top),max(0,bottom-image.height)), (max(0,-left),max(0,right-image.width)), (0,0))
    pixels = np.pad(pixels,pads,mode='reflect')
    left += pads[1][0]; right += pads[1][0]
    top += pads[0][0]; bottom += pads[0][0]
    return np.asarray(Image.fromarray(pixels[top:bottom,left:right]).resize((64,64),Image.Resampling.LANCZOS))


def download(row):
    try:
        request=urllib.request.Request(row['download_url'],headers={'User-Agent':'Kani image research'})
        with urllib.request.urlopen(request,context=TLS,timeout=20) as response:
            content=response.read(8*1024*1024+1)
        if len(content)>8*1024*1024:
            raise ValueError('Image exceeds download bound')
        image=Image.open(io.BytesIO(content))
        if image.width*image.height>30_000_000:
            raise ValueError('Image exceeds decode bound')
        image=image.convert('RGB')
        rotation=int(float(row.get('Rotation') or 0))
        if rotation: image=image.rotate(-rotation,expand=True)
        return row,crop_object(image,row['box']),None
    except Exception as error:
        return row,None,str(error)


def build(args):
    out=Path(args.out)
    if (out/'manifest.json').exists():
        raise ValueError('Dataset already exists; preserve it or choose a new directory')
    config=json.loads((Path(args.parent)/'config.json').read_text())
    subjects=config['subjects']; labels={s:i for i,s in enumerate(subjects)}
    classes={key:name for key,name in csv.reader((Path(args.metadata)/'classes.csv').open()) if name in labels}
    prior={json.loads(line)['image_id'] for line in Path(args.prior_sources).read_text().splitlines()}
    metadata={r['ImageID']:r for r in csv.DictReader((Path(args.metadata)/'images.csv').open())
              if r['ImageID'] not in prior and 'creativecommons.org/licenses/by/2.0' in r.get('License','')}
    choices=defaultdict(list)
    for r in csv.DictReader((Path(args.metadata)/'boxes.csv').open()):
        if r['LabelName'] not in classes or r['ImageID'] not in metadata or r['ImageID'] in REJECTED:
            continue
        if any(r.get(flag,'0')!='0' for flag in ('IsGroupOf','IsDepiction','IsTruncated','IsOccluded')):
            continue
        box=tuple(float(r[k]) for k in ('XMin','XMax','YMin','YMax'))
        if not usable_box(box):
            continue
        choices[classes[r['LabelName']]].append((r['ImageID'],box))
    rng=random.Random(2049); selected=[]; seen=set()
    for subject in sorted(choices,key=lambda s:len(choices[s])):
        candidates=choices[subject];rng.shuffle(candidates);count=0
        for image_id,box in candidates:
            if image_id in seen:continue
            seen.add(image_id); count+=1
            selected.append({**{k:metadata[image_id].get(k,'') for k in ('Author','License','OriginalURL','OriginalLandingURL','Rotation')},
                'image_id':image_id,'subject':subject,'label':labels[subject],'box':box,
                'download_url':f'https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg'})
            if count>=args.per_class:break
    out.mkdir(parents=True,exist_ok=True)
    images=[]; targets=[]; splits=[]; accepted=[]; hashes=set();failures=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row,pixels,error in pool.map(download,selected):
            if error:
                failures.append({'image_id':row['image_id'],'error':error});continue
            digest=hashlib.sha256(pixels.tobytes()).hexdigest()
            if digest in hashes:continue
            hashes.add(digest)
            split='validation' if int(hashlib.sha256(row['image_id'].encode()).hexdigest()[:8],16)%10==0 else 'train'
            images.append(pixels);targets.append(row['label']);splits.append(split)
            accepted.append({**row,'split':split,'pixels_sha256':digest})
            if len(images)%100==0:
                state={'state':'collecting','accepted':len(images),'failed':len(failures),'candidates':len(selected)}
                (out/'status.json').write_text(json.dumps(state)+'\n');print(json.dumps(state),flush=True)
    counts=Counter(splits)
    if counts['train']<100 or counts['validation']<16:
        raise ValueError(f'Too few valid images: {dict(counts)}')
    np.save(out/'images.npy',np.stack(images))
    np.save(out/'labels.npy',np.asarray(targets,dtype=np.int32))
    (out/'splits.json').write_text(json.dumps(splits)+'\n')
    (out/'sources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in accepted))
    (out/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    manifest={'subjects':subjects,'size':64,'images':len(images),'counts':dict(counts),'represented_classes':len(set(targets)),
        'source':'Open Images validation split; excludes every prior v2 source image ID',
        'source_url':'https://storage.googleapis.com/openimages/web/download_v7.html',
        'crop':'human bounding box, square with 15 percent context; reflection padding',
        'box_filter':'area >= 4 percent; normalized aspect ratio <= 2; unoccluded, nontruncated, nongroup, nondepiction annotations',
        'manual_rejections':REJECTED,
        'license':'photos CC BY 2.0; annotations CC BY 4.0; per-image attribution in sources.jsonl',
        'split':'SHA256(image ID) modulo 10; exact cropped-pixel duplicates removed',
        'limitation':'No near-duplicate or cross-split author-remix audit; manual crop review required'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'status.json').write_text(json.dumps({'state':'complete',**manifest})+'\n')
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',default='training-runs/kani-pixels-v2-extended')
    parser.add_argument('--metadata',default='/private/tmp/kani-pixel-metadata')
    parser.add_argument('--prior-sources',default='data/pixels-v1/sources.jsonl')
    parser.add_argument('--out',default='data/pixels-object-crops-v1')
    parser.add_argument('--per-class',type=int,default=24)
    build(parser.parse_args())
