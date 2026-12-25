"""A deterministic little Linux home folder for checking shell commands by running them (on Kaggle, never the Mac).

build(root, variant) writes the same tree for the same variant: a code project, logs, CSV/text data, media files of
known sizes, scripts (one without its execute bit), a tar.gz, a symlink, hidden files, empty files and folders,
and modification times relative to now. The eval uses variant 'eval'; training checks use other variants, so file
names, numbers and log lines differ between them.
"""
import gzip
import hashlib
import io
import os
from pathlib import Path
import random
import stat
import tarfile
import time

DAY = 86400
FIRST = ['alice', 'bob', 'carol', 'dave', 'erin', 'frank', 'grace', 'heidi', 'ivan', 'judy', 'mallory', 'nina', 'oscar',
         'peggy', 'quinn', 'rupert', 'sybil', 'trent', 'uma', 'victor', 'wendy', 'xavier', 'yara', 'zane']
CITIES = ['Seoul', 'Busan', 'Tokyo', 'Paris', 'Berlin', 'Lima', 'Oslo', 'Austin', 'Denver', 'Madrid', 'Cairo', 'Perth']
PRODUCTS = ['widget', 'gadget', 'sprocket', 'gizmo', 'doohickey', 'bolt', 'nut', 'washer']
PATHS = ['/', '/index.html', '/login', '/api/users', '/api/orders', '/static/app.js', '/static/style.css', '/about',
         '/favicon.ico', '/admin', '/search?q=linux', '/api/health']
LEVELS = ['INFO'] * 6 + ['DEBUG'] * 3 + ['WARN'] * 2 + ['ERROR']
MESSAGES = {'INFO': ['user logged in', 'request served', 'cache refreshed', 'job finished', 'connection opened'],
            'DEBUG': ['payload parsed', 'retrying lookup', 'query plan chosen'],
            'WARN': ['slow query', 'disk usage above 80%', 'retrying request'],
            'ERROR': ['database timeout', 'failed to write file', 'connection refused', 'out of memory']}
WORDS = ['apple', 'banana', 'cherry', 'apple', 'date', 'banana', 'apple', 'elderberry', 'fig', 'grape', 'cherry']


class Names:
    """Per-variant names, so training checks never use the eval tree's file and folder names."""
    EVAL = dict(project='webapp', module='server', extra='notes', logs='logs', app='app.log', access='access.log', data='data',
                users='users.csv', sales='sales.csv', numbers='numbers.txt', words='words.txt', config='config.ini',
                mixed='MixedCase.TXT', media='media', photo='photo{}.jpg', clip='clip{}.mp4', song='song.mp3',
                scripts='scripts', backup='backup.sh', cleanup='cleanup.sh', deploy='deploy.py', archive='backup.tar.gz',
                link='users-link.csv', report='report')
    POOLS = dict(project=['shop', 'blog', 'chat', 'tracker', 'portal', 'wiki', 'game', 'crm'],
                 module=['core', 'engine', 'service', 'worker', 'api'], extra=['todo', 'ideas', 'drafts', 'memo'],
                 logs=['log', 'logfiles', 'var_log'], app=['server.log', 'service.log', 'worker.log', 'main.log'],
                 access=['nginx_access.log', 'requests.log', 'web.log'], data=['datasets', 'files', 'records', 'tables'],
                 users=['people.csv', 'customers.csv', 'members.csv', 'staff.csv'],
                 sales=['orders.csv', 'purchases.csv', 'transactions.csv'], numbers=['values.txt', 'scores.txt', 'readings.txt'],
                 words=['fruits.txt', 'items.txt', 'tags.txt'], config=['settings.ini', 'app.ini', 'service.ini'],
                 mixed=['Shouting.TXT', 'CamelNotes.Txt', 'LOUD.txt'], media=['pictures', 'assets', 'uploads'],
                 photo=['img{}.jpg', 'pic_{}.jpg', 'IMG_00{}.jpg'], clip=['video{}.mp4', 'movie{}.mp4'],
                 song=['track.mp3', 'audio.mp3'], scripts=['bin', 'tools', 'jobs'], backup=['sync.sh', 'rotate.sh', 'prune.sh'],
                 cleanup=['tidy.sh', 'purge.sh'], deploy=['release.py', 'publish.py'],
                 archive=['old_reports.tar.gz', 'export.tar.gz', 'archive.tar.gz'], link=['people-link.csv', 'current.csv'],
                 report=['summary', 'quarter', 'export'])

    def __init__(self, variant):
        rng = random.Random('names:' + variant)
        for key, value in self.EVAL.items():
            setattr(self, key, value if variant == 'eval' else rng.choice(self.POOLS[key]))


def _write(path, data, mtime=None, mode=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    path.write_bytes(data)
    if mode is not None:
        path.chmod(mode)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def build(root, variant='eval', now=None):
    root = Path(root)
    rng = random.Random('fixture:' + variant)
    now = int(now or time.time())
    n = Names(variant)
    ago = lambda days: now - int(days * DAY)
    p = root / n.project
    # code project
    files = {
        f'src/{n.module}.py': 'import os\nimport sys\n\n\ndef main():\n    # TODO: read config\n    print("hello")\n\n\nif __name__ == "__main__":\n    main()\n',
        'src/utils.py': 'import json\n\n\ndef load(path):\n    with open(path) as f:\n        return json.load(f)\n\n\ndef add(a, b):\n    return a + b\n',
        'src/db.py': 'import sqlite3\n\n# TODO: connection pool\nDB = "app.db"\n\n\ndef connect():\n    return sqlite3.connect(DB)\n',
        'src/helpers/strings.py': 'def shout(text):\n    return text.upper() + "!"\n\n# FIXME: unicode\n',
        'src/helpers/__init__.py': '',
        'tests/test_utils.py': 'from src.utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n',
        'tests/test_db.py': 'def test_connect():\n    # TODO: use a temp file\n    pass\n',
        'web/app.js': 'const express = require("express");\nconst app = express();\n// TODO: routes\napp.listen(8080);\n',
        'web/style.css': 'body { margin: 0; }\n.header { color: #333; }\n',
        'web/index.html': '<!doctype html>\n<html><head><title>App</title></head><body><h1>Hello</h1></body></html>\n',
        'README.md': f'# {n.project}\n\nA small demo project.\n\n## Setup\n\nRun `make install`.\n',
        'Makefile': 'install:\n\tpip install -r requirements.txt\n\ntest:\n\tpytest\n',
        'requirements.txt': 'flask==3.0.0\nrequests==2.31.0\npytest==8.0.0\n',
        '.env': 'SECRET_KEY=changeme\nDEBUG=true\n',
        '.gitignore': '__pycache__/\n*.log\n.env\nbuild/\n',
        'docs/guide.md': '# Guide\n\nUse the API.\n',
        'docs/api.md': '# API\n\nGET /api/users\n',
    }
    for i, (name, text) in enumerate(sorted(files.items())):
        _write(p / name, text, ago(rng.uniform(0.2, 40) if i % 3 else rng.uniform(0.1, 3)))
    for i in range(6):
        _write(p / 'build' / f'obj{i}.o', bytes(rng.getrandbits(8) for _ in range(512 * (i + 1))), ago(1))
    for i in range(12):
        _write(p / 'node_modules' / f'pkg{i}' / 'index.js', f'module.exports = {i};\n', ago(25))
    # logs
    lines = []
    start = ago(3)
    for i in range(240):
        level = rng.choice(LEVELS)
        t = time.gmtime(start + i * 900)
        lines.append(time.strftime('%Y-%m-%d %H:%M:%S', t) + f' {level} {rng.choice(MESSAGES[level])}')
    _write(root / n.logs / n.app, '\n'.join(lines) + '\n', ago(0.01))
    ips = [f'192.168.1.{rng.randint(2, 60)}' for _ in range(9)] + ['10.0.0.5', '10.0.0.7']
    access = []
    for i in range(300):
        t = time.gmtime(start + i * 600)
        status = rng.choices([200, 304, 404, 500, 301], [70, 10, 12, 4, 4])[0]
        access.append(f'{rng.choice(ips)} - - [{time.strftime("%d/%b/%Y:%H:%M:%S +0000", t)}] '
                      f'"{rng.choice(["GET"] * 5 + ["POST"])} {rng.choice(PATHS)} HTTP/1.1" {status} {rng.randint(120, 9000)}')
    _write(root / n.logs / n.access, '\n'.join(access) + '\n', ago(0.01))
    _write(root / n.logs / (n.app + '.1'), '\n'.join(lines[:60]) + '\n', ago(4))
    _write(root / n.logs / (n.app + '.2.gz'), gzip.compress(('\n'.join(lines[60:120]) + '\n').encode(), mtime=0), ago(9))
    _write(root / n.logs / 'old' / 'install.log', 'installed ok\n', ago(120))
    # data
    people = []
    for i in range(1, 31):
        people.append(f'{i},{rng.choice(FIRST).title()},{rng.randint(18, 70)},{rng.choice(CITIES)}')
    _write(root / n.data / n.users, 'id,name,age,city\n' + '\n'.join(people) + '\n', ago(2))
    sales = []
    for i in range(50):
        d = time.strftime('%Y-%m-%d', time.gmtime(ago(60 - i)))
        sales.append(f'{d},{rng.choice(PRODUCTS)},{rng.randint(1, 20)},{rng.randint(2, 90)}.{rng.randint(0, 99):02d}')
    _write(root / n.data / n.sales, 'date,product,qty,price\n' + '\n'.join(sales) + '\n', ago(5))
    _write(root / n.data / n.numbers, '\n'.join(str(rng.randint(1, 500)) for _ in range(40)) + '\n', ago(6))
    words = [rng.choice(WORDS) for _ in range(60)]
    _write(root / n.data / n.words, '\n'.join(words) + '\n', ago(6))
    _write(root / n.data / n.config, '[server]\nport = 8080\nhost = 0.0.0.0\n\n[db]\nname = app\nuser = admin\n', ago(15))
    _write(root / n.data / f'{n.extra} for later.txt', 'buy milk\ncall mom\nfix bike\n', ago(1))
    _write(root / n.data / 'empty.txt', '', ago(10))
    _write(root / n.data / n.mixed, 'Upper and lower\n', ago(10))
    (root / n.data / 'empty_dir').mkdir(parents=True, exist_ok=True)
    # media: sizes in KiB, sparse-free so du and ls agree
    for i, kib in enumerate([12, 340, 1800, 64, 2600]):
        _write(root / n.media / n.photo.format(i + 1), bytes(rng.getrandbits(8) for _ in range(256)) * (kib * 4), ago(10 + i * 7))
    for i, mib in enumerate([3, 7]):
        _write(root / n.media / n.clip.format(i + 1), rng.randbytes(1024) * (mib * 1024), ago(20 + i))
    _write(root / n.media / n.song, b'ID3' + bytes(800 * 1024), ago(50))
    # scripts
    _write(root / n.scripts / n.backup, '#!/bin/bash\necho "backing up"\n', ago(8), 0o644)
    _write(root / n.scripts / n.cleanup, '#!/bin/bash\necho "cleaning"\n', ago(8), 0o755)
    _write(root / n.scripts / n.deploy, '#!/usr/bin/env python3\nprint("deploy")\n', ago(8), 0o644)
    # archive with three files
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for name, text in [(f'{n.report}/summary.txt', 'all good\n'), (f'{n.report}/numbers.csv', 'a,b\n1,2\n'), (f'{n.report}/readme.md', '# report\n')]:
            info = tarfile.TarInfo(name); data = text.encode(); info.size = len(data); info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
    _write(root / n.archive, buffer.getvalue(), ago(3))
    _write(root / '.bashrc', 'alias ll="ls -la"\nexport EDITOR=vim\n', ago(30))
    _write(root / '.config' / 'app' / 'settings.json', '{"theme": "dark", "fontSize": 14}\n', ago(12))
    link = root / n.link
    if not link.is_symlink():
        link.symlink_to(f'{n.data}/{n.users}')
    for folder in [root / n.data / 'empty_dir']:
        os.utime(folder, (ago(10), ago(10)))
    return n


def snapshot(root):
    """Everything a command could change: paths, types, exec bits, contents. Order-independent."""
    root = Path(root)
    lines = []
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            lines.append(f'L {rel} -> {os.readlink(path)}')
        elif path.is_dir():
            lines.append(f'D {rel}')
        else:
            mode = path.stat().st_mode
            lines.append(f'F {rel} {"x" if mode & stat.S_IXUSR else "-"} {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}')
    return lines
