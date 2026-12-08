import concurrent.futures
import io
import json
from pathlib import Path
import time
import urllib.request
import zipfile

from PIL import Image
from vqa_data import pixels, split_for, worksheets, write_rows


def download(url, path):
    if path.exists():
        return path
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response, path.with_suffix('.part').open('wb') as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            path.with_suffix('.part').replace(path)
            return path
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def annotations(root, kind, split):
    path = download(f'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_{kind}_{split}_mscoco.zip', root / f'{kind}-{split}.zip')
    with zipfile.ZipFile(path) as archive:
        payload = json.loads(archive.read(archive.namelist()[0]))
    (root / f'{kind}-{split}-license.json').write_text(json.dumps(payload.get('license', {})))
    return payload['questions' if kind == 'Questions' else 'annotations']


def prepare(root, train_images=8000, val_images=600, practice=12000):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = worksheets(root, practice)
    for official, subset, limit in [('Train', 'train2014', train_images), ('Val', 'val2014', val_images)]:
        questions = {r['question_id']: r for r in annotations(root, 'Questions', official)}
        answers = annotations(root, 'Annotations', official)
        ids = sorted({r['image_id'] for r in answers}, key=lambda i: split_for(f'{subset}-{i}') + str(i))
        import random
        random.Random(811).shuffle(ids)
        chosen = set(ids[:limit])
        (root / subset).mkdir(exist_ok=True)

        def fetch(image_id):
            name = f'COCO_{subset}_{image_id:012d}.jpg'
            path = root / subset / name
            try:
                if not path.exists():
                    url = f'https://s3.amazonaws.com/images.cocodataset.org/{subset}/{name}'
                    with urllib.request.urlopen(url, timeout=45) as response:
                        raw = response.read(20 * 1024 * 1024)
                    with Image.open(io.BytesIO(raw)) as image:
                        Image.fromarray(pixels(image, 160)).save(path, quality=95)
                return image_id
            except Exception as error:
                print(json.dumps({'download_failed': image_id, 'error': str(error)}), flush=True)
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            available = {i for i in pool.map(fetch, sorted(chosen)) if i is not None}
        if len(available) < len(chosen) * .9:
            raise RuntimeError('More than 10% of training images failed to download')
        for row in answers:
            image_id = row['image_id']
            if image_id not in available:
                continue
            answer = row['multiple_choice_answer']
            if sum(r['answer'] == answer for r in row['answers']) < 3:
                continue
            key = f'{subset}-{image_id}'
            split = 'train' if official == 'Train' else ('test' if split_for(key) == 'test' else 'validation')
            rows.append(dict(image_id=key, image=f'{subset}/COCO_{subset}_{image_id:012d}.jpg', split=split,
                             source='VQAv2', question=questions[row['question_id']]['question'], answer=answer,
                             answers=[r['answer'] for r in row['answers']], category=row['answer_type']))
        print(json.dumps({'prepared': subset, 'images': len(available), 'rows': len(rows)}), flush=True)
    write_rows(root, rows)
    return rows


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    prepare(args.out)
