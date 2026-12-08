"""Kani Aspectus broad pictures: builds 160 x 160 JPEG shards from four sources on a free Kaggle CPU session.

Every picture is opened with Pillow, turned upright (EXIF), put on white where see-through, squeezed whole to SIZE x SIZE
and stored as a JPEG inside shard files with one index line each:
    {"id", "shard", "offset", "length", "split", "captions": {style: [text, ...]}}
Styles tell the describer which kind of description it is learning (the trainer feeds the style in):
    narrative  people describing a photo out loud (Localized Narratives)
    short      one-sentence photo captions (COCO)
    detailed   long careful descriptions (DOCCI)
    caption    "The image shows ..." captions of public-domain art, museum objects and nature photos (PD12M)
    prompt     the text an AI picture was made from, cleaned (DiffusionDB): AI art, anime, fantasy, portraits
    (Megalith photos also get "caption": Florence-2 captions, the same kind PD12M has.)

Sources and licenses (credit them when the model ships):
    COCO 2017 pictures (Flickr, see cocodataset.org terms) + COCO captions (CC BY 4.0) + Localized Narratives (CC BY 4.0)
    DOCCI (Google, CC BY 4.0, pictures and descriptions)
    PD12M (Spawning; pictures public domain / CC0, captions CDLA-Permissive-2.0); only pictures under ~1.6 megapixels
    DiffusionDB 2M (CC0 1.0); only pictures and prompts scored safe by its own NSFW scores, plus a word filter
    Megalith-10m (Flickr photos marked CC0, public domain or no known copyright; link list MIT, madebyollin), pictures
        from the drawthingsai/megalith-10m copy, captions from aipicasso/megalith-10m-florence2 (MIT); a word filter
        drops captions that mention nudity or gore

--source-name stores a source under another folder name (pd12m2, megalith1, ...) so several sessions can each add a
part; the trainer treats a trailing number as the same source.

Splits: a source's own validation/test where it has one, else 1% validation and 1% test by a hash of the id (DiffusionDB:
of the cleaned prompt, so the same prompt never sits on both sides). Test rows are never used for training or for
picking checkpoints.

    python build_data.py --out /kaggle/working/aspectus-data --coco-root /kaggle/input/coco-2017-dataset/coco2017
    python build_data.py --out /tmp/a --limit 40          # a quick check of every source
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import threading
import time
import urllib.request
import zipfile

from PIL import Image, ImageOps

SIZE, QUALITY, SHARD_BYTES = 160, 90, 256 * 2 ** 20
AGENT = {'User-Agent': 'kani-aspectus-data'}
NARRATIVES = 'https://storage.googleapis.com/localized-narratives/annotations/'
DOCCI = 'https://storage.googleapis.com/docci/data/'
PD12M = 'https://huggingface.co/datasets/Spawning/PD12M/resolve/main/metadata/pd12m.{:03d}.parquet'
DIFFUSIONDB = 'https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/'
MEGALITH = 'https://huggingface.co/datasets/drawthingsai/megalith-10m/resolve/main/'
FLORENCE = 'https://huggingface.co/datasets/aipicasso/megalith-10m-florence2/resolve/main/metadata.csv'
COCO_HTTP = 'http://images.cocodataset.org/{split}2017/{id:012d}.jpg'


def opener(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout)


def fetch(url, tries=4):
    for attempt in range(tries):
        try:
            with opener(url, 60) as response:
                return response.read()
        except Exception:
            time.sleep(1 + 2 * attempt)
    return None


def download(url, path):
    if not path.exists():
        temp = path.with_suffix(path.suffix + '.part')
        with opener(url, 300) as response, open(temp, 'wb') as out:
            while chunk := response.read(1 << 22):
                out.write(chunk)
        temp.replace(path)
    return path


def bucket(text):
    """0 = validation, 1 = test, else train (1% each, fixed by a hash)."""
    value = int(hashlib.sha1(text.encode('utf-8')).hexdigest()[:8], 16) % 100
    return 'validation' if value == 0 else 'test' if value == 1 else 'train'


def shrink(data):
    image = Image.open(io.BytesIO(data))
    image.draft('RGB', (SIZE * 2, SIZE * 2))
    image = ImageOps.exif_transpose(image)
    if image.mode in ('RGBA', 'LA', 'PA') or (image.mode == 'P' and 'transparency' in image.info):
        image = Image.alpha_composite(Image.new('RGBA', image.size, (255, 255, 255, 255)), image.convert('RGBA'))
    image = image.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BICUBIC, reducing_gap=3.0)
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=QUALITY, optimize=True)
    return out.getvalue()


class Shards:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index = open(self.folder / 'index.jsonl', 'w', encoding='utf-8')
        self.number, self.handle, self.count, self.bytes = 0, None, 0, 0
        self.lock = threading.Lock()
        self.next_shard()

    def next_shard(self):
        if self.handle:
            self.handle.close()
        self.name = f'shard-{self.number:04d}.bin'
        self.number += 1
        self.handle = open(self.folder / self.name, 'wb')

    def add(self, row, jpeg):
        with self.lock:
            if self.handle.tell() + len(jpeg) > SHARD_BYTES:
                self.next_shard()
            offset = self.handle.tell()
            self.handle.write(jpeg)
            self.index.write(json.dumps({**row, 'shard': self.name, 'offset': offset, 'length': len(jpeg)}, ensure_ascii=False) + '\n')
            self.count += 1
            self.bytes += len(jpeg)

    def close(self):
        self.handle.close()
        self.index.close()


def run_jobs(name, jobs, work, shards, threads, deadline):
    """jobs: (row, loader) pairs; loader() returns picture bytes or None. Stops at the deadline."""
    started, failed = time.time(), 0

    def one(job):
        row, load = job
        if time.time() > deadline:
            return False
        try:
            data = load()
            if data is None:
                return False
            shards.add(row, work(data))
            return True
        except Exception:
            return False
    with ThreadPoolExecutor(threads) as pool:
        for count, ok in enumerate(pool.map(one, jobs), 1):
            failed += not ok
            if count % 5000 == 0:
                print(json.dumps({'source': name, 'done': count, 'stored': shards.count, 'failed': failed,
                                  'mb': round(shards.bytes / 2 ** 20), 'per_second': round(count / (time.time() - started), 1)}), flush=True)
    print(json.dumps({'source': name, 'stored': shards.count, 'failed': failed, 'mb': round(shards.bytes / 2 ** 20),
                      'minutes': round((time.time() - started) / 60, 1)}), flush=True)


# ------------------------------------------------------------------------------------------------------------- COCO
def coco(args, out, deadline):
    narratives = {}
    for split in ('train', 'val'):
        with opener(NARRATIVES + f'coco_{split}_captions.jsonl') as response:
            for line in io.TextIOWrapper(response, encoding='utf-8'):
                row = json.loads(line)
                text = ' '.join(row['caption'].split())
                if text:
                    narratives.setdefault((split, int(row['image_id'])), []).append(text)
    short = {}
    for split in ('train', 'val'):
        path = Path(args.coco_root) / 'annotations' / f'captions_{split}2017.json' if args.coco_root else None
        if path and path.exists():
            data = json.loads(path.read_text())
        else:  # no Kaggle COCO attached (a local check): the official annotation zip
            archive = download('http://images.cocodataset.org/annotations/annotations_trainval2017.zip', Path(args.cache) / 'coco-annotations.zip')
            with zipfile.ZipFile(archive) as z:
                data = json.loads(z.read(f'annotations/captions_{split}2017.json'))
        for a in data['annotations']:
            short.setdefault((split, int(a['image_id'])), []).append(' '.join(a['caption'].split()))
    keys = sorted(set(narratives) | set(short))
    val = sorted(k for k in keys if k[0] == 'val')
    held = {k: ('validation' if i < len(val) // 2 else 'test') for i, k in enumerate(val)}  # val2017: half each

    def loader(split, image_id):
        local = Path(args.coco_root or '/nonexistent') / f'{split}2017' / f'{image_id:012d}.jpg'
        return (lambda: local.read_bytes()) if local.exists() else (lambda: fetch(COCO_HTTP.format(split=split, id=image_id)))
    jobs = []
    for key in keys:
        captions = {}
        if key in narratives:
            captions['narrative'] = narratives[key]
        if key in short:
            captions['short'] = short[key]
        jobs.append(({'id': f'coco-{key[0]}-{key[1]}', 'split': held.get(key, 'train'), 'captions': captions}, loader(*key)))
    if args.limit:
        jobs = jobs[:args.limit // 2] + [j for j in jobs if j[0]['split'] != 'train'][:args.limit // 2]
    shards = Shards(out / 'coco')
    run_jobs('coco', jobs, shrink, shards, args.threads, deadline)
    shards.close()


# ------------------------------------------------------------------------------------------------------------ DOCCI
def first_words(text, limit=110):
    """Whole sentences up to about `limit` words, so a long description still ends cleanly."""
    sentences, kept, words = re.split(r'(?<=[.!?])\s+', ' '.join(text.split())), [], 0
    for sentence in sentences:
        if kept and words + len(sentence.split()) > limit:
            break
        kept.append(sentence)
        words += len(sentence.split())
    return ' '.join(kept)


def settle(pending, stored, failed):
    for future in pending:
        try:
            future.result()
            stored += 1
        except Exception:
            failed += 1
    pending.clear()
    return stored, failed


def docci(args, out, deadline):
    rows = {}
    with opener(DOCCI + 'docci_descriptions.jsonlines') as response:
        for line in io.TextIOWrapper(response, encoding='utf-8'):
            row = json.loads(line)
            rows[row['image_file']] = row
    test = sorted(name for name, row in rows.items() if row['split'] != 'train')
    validation = set([name for name in test if rows[name]['split'] == 'test'][:1000])
    shards, stored, failed = Shards(out / 'docci'), 0, 0
    lock = threading.Lock()
    with opener(DOCCI + 'docci_images.tar.gz', 600) as response, tarfile.open(fileobj=response, mode='r|gz') as archive, \
            ThreadPoolExecutor(args.threads) as pool:
        pending = []
        for member in archive:
            if time.time() > deadline or (args.limit and stored + len(pending) >= args.limit):
                break
            name = Path(member.name).name
            if not member.isfile() or name not in rows:
                continue
            data = archive.extractfile(member).read()
            row = rows[name]
            split = 'train' if row['split'] == 'train' else 'validation' if name in validation else 'test'
            entry = {'id': 'docci-' + row['example_id'], 'split': split, 'captions': {'detailed': [first_words(row['description'])]}}
            pending.append(pool.submit(lambda e=entry, d=data: shards.add(e, shrink(d))))
            if len(pending) >= 4 * args.threads:  # the tar streams; keep only a few pictures in memory
                stored, failed = settle(pending, stored, failed)
        stored, failed = settle(pending, stored, failed)
    print(json.dumps({'source': 'docci', 'stored': shards.count, 'failed': failed, 'mb': round(shards.bytes / 2 ** 20)}), flush=True)
    shards.close()


# ------------------------------------------------------------------------------------------------------------ PD12M
def pd12m(args, out, deadline):
    import pyarrow.parquet as pq
    jobs, target = [], args.limit or args.pd12m
    for number in range(args.pd12m_from, 124):  # the first session took files 0-11; later parts start further on
        if len(jobs) >= target:
            break
        path = download(PD12M.format(number), Path(args.cache) / f'pd12m.{number:03d}.parquet')
        table = pq.read_table(path, columns=['id', 'url', 'caption', 'width', 'height', 'mime_type', 'license']).to_pylist()
        path.unlink()
        for row in table:
            w, h = int(row['width'] or 0), int(row['height'] or 0)
            caption = ' '.join((row['caption'] or '').split())
            if (row['mime_type'] in ('image/jpeg', 'image/png') and 256 <= min(w, h) and w * h <= 1_600_000
                    and len(caption.split()) >= 6 and row['license']):
                jobs.append(({'id': 'pd12m-' + row['id'], 'split': bucket(row['id']), 'captions': {'caption': [caption]},
                              'license': row['license']}, (lambda url=row['url']: fetch(url))))
                if len(jobs) >= target:
                    break
    shards = Shards(out / (args.source_name or 'pd12m'))
    run_jobs('pd12m', jobs, shrink, shards, args.threads * 2, deadline)
    shards.close()


# --------------------------------------------------------------------------------------------------------- Megalith
PHOTO_UNSAFE = re.compile(r'\b(nsfw|nude|nudes|nudity|naked|topless|nipples?|breasts?|boobs?|genitals?|penis|vagina|buttocks|'
                          r'porn\w*|erotic\w*|sexual\w*|sexy|sex|lingerie|underwear|bra|panties|thong|'
                          r'gore|gory|corpses?|dead body|decapitat\w*|mutilat\w*|bloody)\b', re.I)


def flickr_page(text):
    return (text or '').strip().rstrip('/')


def megalith(args, out, deadline):
    """Tar parts of drawthingsai/megalith-10m (about 9,600 Flickr photos each, 1024 pixels on the long side) streamed
    straight from Hugging Face; each photo gets its Florence-2 caption, matched by its Flickr page."""
    import csv
    import pyarrow.parquet as pq
    numbers = list(range(args.megalith_from, args.megalith_to))
    if args.limit:
        numbers = numbers[:1]
    wanted = set()
    for number in numbers:  # the photos each part holds (small metadata files)
        path = download(MEGALITH + f'{number:05d}.parquet', Path(args.cache) / f'megalith-{number:05d}.parquet')
        table = pq.read_table(path, columns=['caption', 'status'])
        wanted.update(flickr_page(c) for c, s in zip(table.column('caption').to_pylist(), table.column('status').to_pylist()) if s == 'success')
        path.unlink()
    started = time.time()
    path = download(FLORENCE, Path(args.cache) / 'megalith-florence2.csv')
    captions, dropped = {}, 0
    csv.field_size_limit(1 << 24)
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            page = flickr_page(row[0])
            if page not in wanted:
                continue
            text = first_words(row[1])
            if len(text.split()) < 6 or PHOTO_UNSAFE.search(text):
                dropped += 1
                continue
            captions[page] = text
    path.unlink()
    del wanted
    print(json.dumps({'source': 'megalith', 'parts': len(numbers), 'captioned': len(captions), 'dropped': dropped,
                      'minutes': round((time.time() - started) / 60, 1)}), flush=True)

    shards = Shards(out / (args.source_name or 'megalith'))
    cap = args.limit or args.max_pictures
    room = threading.BoundedSemaphore(8 * args.threads)  # pictures waiting to be shrunk, so memory stays small
    failed = [0]

    def store(row, jpeg):
        try:
            shards.add(row, shrink(jpeg))
        except Exception:
            failed[0] += 1
        finally:
            room.release()

    def one_part(number, pool):
        done = set()  # photos already stored, so a retried part never stores one twice
        for attempt in range(4):
            try:
                with opener(MEGALITH + f'{number:05d}.tar', 600) as response, tarfile.open(fileobj=response, mode='r|') as archive:
                    pictures, metas = {}, {}
                    for member in archive:
                        if time.time() > deadline or shards.count >= cap:
                            return
                        key, _, kind = member.name.rpartition('.')
                        if kind not in ('jpg', 'json') or not member.isfile():
                            continue
                        data = archive.extractfile(member).read()
                        (pictures if kind == 'jpg' else metas)[key] = data
                        if key not in pictures or key not in metas:
                            continue
                        page = flickr_page(json.loads(metas.pop(key)).get('caption'))
                        jpeg = pictures.pop(key)
                        text = captions.get(page)
                        if not text or page in done:
                            continue
                        done.add(page)
                        photo = page.rsplit('/', 1)[-1]
                        row = {'id': 'mg-' + photo, 'split': bucket('megalith-' + photo), 'captions': {'caption': [text]}, 'page': page}
                        room.acquire()
                        pool.submit(store, row, jpeg)
                return
            except Exception as error:
                print(json.dumps({'source': 'megalith', 'part': number, 'attempt': attempt, 'error': repr(error)[:200]}), flush=True)
                time.sleep(10 * (attempt + 1))

    with ThreadPoolExecutor(args.threads) as pool, ThreadPoolExecutor(args.megalith_streams) as streams:
        for count, _ in enumerate(streams.map(lambda n: one_part(n, pool), numbers), 1):
            if count % 5 == 0 or count == len(numbers):
                print(json.dumps({'source': 'megalith', 'parts': count, 'stored': shards.count, 'failed': failed[0],
                                  'mb': round(shards.bytes / 2 ** 20), 'minutes': round((time.time() - started) / 60, 1)}), flush=True)
            if shards.count >= cap or time.time() > deadline:
                break
    print(json.dumps({'source': 'megalith', 'stored': shards.count, 'failed': failed[0], 'mb': round(shards.bytes / 2 ** 20)}), flush=True)
    shards.close()


# ------------------------------------------------------------------------------------------------------ DiffusionDB
UNSAFE = re.compile(r'\b(nsfw|nude|nudity|naked|topless|nipples?|breasts?|boobs?|cleavage|busty|lingerie|underwear|bikini|'
                    r'sexy|sexual|seductive|erotic|porn\w*|hentai|lewd|fetish|bdsm|bondage|sex|genitals?|penis|vagina|'
                    r'gore|gory|blood\w*|corpse|dead|death|kill\w*|murder\w*|decapitat\w*|mutilat\w*|suicide|torture|'
                    r'loli|lolita|shota|child|children|kid|kids|teen|teens|teenager|teenage|underage|young girl|little girl|schoolgirl|schoolboy|'
                    r'school ?uniform|minor|toddler|infant|\d+ ?years? ?-?old|year[ -]old|'
                    r'nazi|swastika|hitler|trump|biden|putin|obama)\b', re.I)
BOILERPLATE = re.compile(r'artstation|trending|octane|unreal engine|cgsociety|deviantart|pixiv|behance|instagram|'
                         r'\b\d+ ?k\b|\bhd\b|detail|pixabay|polycount|zbrush|substance|\bpbr\b|photoshop|blender|\bc4d\b|cinema ?4d|\bmaya\b|'
                         r'\bhdr\b|uhd|masterpiece|best quality|high quality|highly detailed|ultra detailed|'
                         r'hyper ?detailed|extremely detailed|intricate|sharp focus|award[- ]winning|featured|unsplash|'
                         r'photorealistic|hyperrealistic|hyper realistic|ultra realistic|ultrarealistic|realistic|'
                         r'cinematic|volumetric|ray ?tracing|rtx|render|octane|vray|redshift|smooth|elegant|'
                         r'\bf/|\bf\d|\d+ ?mm\b|dslr|canon|nikon|sony|leica|kodak|portra|'
                         r'wallpaper|poster|trending|by\b|style of|inspired by|in the style|art by|artist|'
                         r'greg rutkowski|alphonse mucha|artgerm|wlop|sakimichan|ross tran|loish|ilya kuvshinov|makoto shinkai|'
                         r'studio ghibli|krenz|craig mullins|james jean|beeple|moebius|zdzislaw|beksinski|rossdraws', re.I)


ART_WORDS = set('''anime manga cartoon comic illustration painting painted watercolor watercolour oil acrylic gouache sketch drawing
digital art artwork fantasy sci fi scifi cyberpunk steampunk solarpunk neon portrait landscape character concept dragon castle knight
robot cyborg android alien spaceship galaxy nebula planet wizard witch elf dwarf orc demon angel goddess god monster creature mech samurai
ninja pixel poly isometric sculpture statue surreal surrealism abstract minimalist minimalism vaporwave synthwave retro vintage gothic
baroque renaissance impressionism impressionist expressionism cubism ukiyo art deco nouveau futuristic dystopian utopian apocalyptic
post magical magic mystical ethereal glowing bioluminescent cosmic celestial underwater forest jungle desert mountains ocean waves
aurora sunset sunrise twilight moonlight starry cinematic lighting colorful vibrant pastel monochrome sepia noir chibi kawaii cute
fluffy tiny giant ancient medieval victorian steampunk mechanical biomechanical organic crystal crystals ice fire flames lava smoke
fog mist rain snow storm lightning clouds sky city skyline street alley temple ruins cathedral palace tower bridge village cottage
interior room library cafe kitchen garden flowers flower roses cherry blossom tree trees leaves autumn winter spring summer
girl boy woman man warrior princess queen king prince hero heroine wolf fox cat dog owl bird birds horse deer bear lion tiger
whale fish octopus jellyfish butterfly insect mushroom mushrooms 3d render lowpoly voxel claymation papercraft origami stained glass
mosaic tapestry mural graffiti poster tarot card emblem logo icon sticker tattoo silhouette symmetrical portrait closeup close up
wide angle aerial view top down perspective macro photo photograph photography'''.split())


def descriptive_words(args):
    """Words people use when describing photos (Localized Narratives on COCO) plus art words: a prompt fragment with
    none of them is an artist name or a tag, and two unknown words in a row are probably a person's name."""
    import collections
    counts = collections.Counter()
    path = download(NARRATIVES + 'coco_train_captions.jsonl', Path(args.cache) / 'coco_train_captions.jsonl')
    for line in open(path, encoding='utf-8'):
        counts.update(re.findall(r'[a-z]+', json.loads(line)['caption'].lower()))
    path = download(DOCCI + 'docci_descriptions.jsonlines', Path(args.cache) / 'docci_descriptions.jsonlines')
    for line in open(path, encoding='utf-8'):
        counts.update(re.findall(r'[a-z]+', json.loads(line)['description'].lower()))
    annotations = Path(args.coco_root or '/nonexistent') / 'annotations' / 'captions_train2017.json'
    if annotations.exists():
        for a in json.loads(annotations.read_text())['annotations']:
            counts.update(re.findall(r'[a-z]+', a['caption'].lower()))
    return {w for w, c in counts.items() if c >= 3} | ART_WORDS


def clean_prompt(prompt, words=None):
    if words is not None:
        tokens = re.findall(r'[a-z]+', (prompt or '').lower())
        if any(len(a) > 2 and len(b) > 2 and a not in words and b not in words for a, b in zip(tokens, tokens[1:])):
            return None  # a name (artist, celebrity, politician) or jargon: skip the whole prompt
    text = re.sub(r'https?://\S+|--\w+(\s+[\w:.]+)?|::-?[\d.]*|\[|\]|\{|\}|<[^>]*>', ' ', prompt or '')
    text = re.sub(r'\(([^()]*?)(:[\d.]+)?\)', r'\1', text)  # (word:1.2) -> word
    kept = []
    for part in re.split(r'[,|;]+', text):
        part = ' '.join(part.split()).strip(' .-')
        if not part or BOILERPLATE.search(part) or len(part) > 160:
            continue
        if words is not None and not any(w in words for w in re.findall(r'[a-z]+', part.lower())):
            continue
        if part.lower() not in (k.lower() for k in kept):
            kept.append(part)
        if len(kept) == 6:
            break
    text = ', '.join(kept)
    if len(text.split()) < 4 or not re.search(r'[a-zA-Z]{3}', text) or re.search(r'[^\x00-\x7f]', text):
        return None
    return text[0].upper() + text[1:] + '.'


def diffusiondb(args, out, deadline):
    import pyarrow.parquet as pq
    meta = pq.read_table(download(DIFFUSIONDB + 'metadata.parquet', Path(args.cache) / 'diffusiondb-metadata.parquet'),
                         columns=['image_name', 'prompt', 'part_id', 'image_nsfw', 'prompt_nsfw']).to_pylist()
    keep, seen_prompts, words = {}, {}, descriptive_words(args)
    for row in meta:
        if row['image_nsfw'] is None or row['image_nsfw'] >= 0.1 or row['prompt_nsfw'] is None or row['prompt_nsfw'] >= 0.1:
            continue
        if UNSAFE.search(row['prompt'] or ''):
            continue
        text = clean_prompt(row['prompt'], words)
        if not text:
            continue
        key = text.lower()
        if seen_prompts.get(key, 0) >= 2:  # people re-ran prompts many times: keep at most two pictures per prompt
            continue
        seen_prompts[key] = seen_prompts.get(key, 0) + 1
        keep.setdefault(row['part_id'], {})[row['image_name']] = {'id': 'ddb-' + Path(row['image_name']).stem,
                                                                    'split': bucket(key), 'captions': {'prompt': [text]}}
    del meta
    print(json.dumps({'source': 'diffusiondb', 'kept_after_filters': sum(len(v) for v in keep.values()), 'parts': len(keep)}), flush=True)
    # the parts with the most usable pictures first (each part is a 633 MB download)
    shards, parts = Shards(out / 'diffusiondb'), sorted(keep, key=lambda part: -len(keep[part]))[:args.diffusiondb_parts]
    if args.limit:
        parts = parts[:1]
    started = time.time()

    def get_part(part):
        """The part's zip, checked; None when it stays broken (a cut download or an error page), so it is skipped."""
        path = Path(args.cache) / f'ddb-{part:06d}.zip'
        for attempt in range(4):
            try:
                download(DIFFUSIONDB + f'images/part-{part:06d}.zip', path)
                if zipfile.is_zipfile(path):
                    return path
                print(json.dumps({'source': 'diffusiondb', 'part': part, 'bad_zip_bytes': path.stat().st_size}), flush=True)
            except Exception as error:
                print(json.dumps({'source': 'diffusiondb', 'part': part, 'error': repr(error)[:200]}), flush=True)
            path.unlink(missing_ok=True)
            time.sleep(10 * (attempt + 1))
        return None
    with ThreadPoolExecutor(2) as downloader, ThreadPoolExecutor(args.threads) as pool:
        future = downloader.submit(get_part, parts[0]) if parts else None
        for i, part in enumerate(parts):
            if time.time() > deadline:
                break
            path = future.result()
            future = downloader.submit(get_part, parts[i + 1]) if i + 1 < len(parts) else None
            if path is None:
                continue
            with zipfile.ZipFile(path) as z:
                wanted = [(keep[part][n], n) for n in z.namelist() if n in keep[part]]
                if args.limit:
                    wanted = wanted[:args.limit]
                blobs = [(row, z.read(name)) for row, name in wanted]
            path.unlink()
            list(pool.map(lambda job: shards.add(job[0], shrink(job[1])), blobs))
            if (i + 1) % 10 == 0:
                print(json.dumps({'source': 'diffusiondb', 'parts': i + 1, 'stored': shards.count, 'mb': round(shards.bytes / 2 ** 20),
                                  'minutes': round((time.time() - started) / 60, 1)}), flush=True)
    if future is not None:
        future.cancel()
    print(json.dumps({'source': 'diffusiondb', 'stored': shards.count, 'mb': round(shards.bytes / 2 ** 20)}), flush=True)
    shards.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='/kaggle/working/aspectus-data')
    parser.add_argument('--cache', default='/tmp/aspectus-cache')
    parser.add_argument('--coco-root', default='')
    parser.add_argument('--sources', default='docci,coco,diffusiondb,pd12m')
    parser.add_argument('--pd12m', type=int, default=320_000, help='PD12M pictures to take')
    parser.add_argument('--pd12m-from', type=int, default=0, help='first PD12M metadata file (the first session used 0-11)')
    parser.add_argument('--megalith-from', type=int, default=0, help='first drawthingsai/megalith-10m tar part (0-958)')
    parser.add_argument('--megalith-to', type=int, default=220, help='one past the last tar part')
    parser.add_argument('--megalith-streams', type=int, default=3, help='tar parts downloading at once')
    parser.add_argument('--max-pictures', type=int, default=1_800_000, help='stop a streamed source here (Kaggle keeps ~19 GB of output)')
    parser.add_argument('--source-name', default='', help='folder name for this part, e.g. pd12m2 or megalith1')
    parser.add_argument('--diffusiondb-parts', type=int, default=1000, help='DiffusionDB 2M parts (1,000 pictures each) to read')
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0, help='a few pictures per source, for a check')
    parser.add_argument('--hours', type=float, default=11.0, help='stop adding pictures after this long (Kaggle stops at 12)')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    began = time.time()
    sources = args.sources.split(',')
    for number, name in enumerate(sources):
        # each source gets an even share of the time that is left, so one slow source cannot starve the rest
        deadline = time.time() + (began + args.hours * 3600 - time.time()) / (len(sources) - number)
        print(f'== {name}', flush=True)
        try:
            {'coco': coco, 'docci': docci, 'pd12m': pd12m, 'diffusiondb': diffusiondb, 'megalith': megalith}[name](args, out, deadline)
        except Exception:  # one source failing must not cost the others
            import traceback
            traceback.print_exc()
            print(f'!! {name} failed; its shards so far are kept', flush=True)
    summary = {}
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and (p / 'index.jsonl').exists()):
        counts = {}
        for line in open(folder / 'index.jsonl', encoding='utf-8'):
            split = json.loads(line)['split']
            counts[split] = counts.get(split, 0) + 1
        summary[folder.name] = counts
    (out / 'summary.json').write_text(json.dumps({'sources': summary, 'hours': round((time.time() - began) / 3600, 2), 'size': SIZE}, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    # Kaggle kernel hashtagpro/kani-aspectus-pd12m2, written by make_data_kernels.py
    import sys
    sys.argv = ["build_data.py", "--out", "/kaggle/working/aspectus-data", "--source-name", "pd12m2", "--hours", "10.5", "--threads", "16", "--sources", "pd12m", "--pd12m-from", "16", "--pd12m", "1800000", "--threads", "64"]
    main()
