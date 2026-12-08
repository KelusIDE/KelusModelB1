"""Sample programs for a look: python3 -I data/shape2_preview.py out.json [seed] [shape1_count]"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_spec import Spec  # noqa: E402
from shape_families import FAMILIES  # noqa: E402
from shape2_families import GAME, Look, paint_shape1, program  # noqa: E402

out, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
count = int(sys.argv[3]) if len(sys.argv) > 3 else 12
only = sys.argv[4].split(',') if len(sys.argv) > 4 else None
r = random.Random(seed)
items = []
for key, info in GAME.items():
    if only and key not in only:
        continue
    s = Spec(r)
    look = Look(r)
    items.append({'name': info['names'][0], 'program': '\n'.join(program(info['fn'], s, look, info['names'][0]))})
if not only:
    for key in r.sample(sorted(FAMILIES), count):
        info = FAMILIES[key]
        s = Spec(r)
        lines = [f"# {info['names'][0]}"] + info['fn'](s) + s.fit_line()
        look = Look(r)
        items.append({'name': info['names'][0] + ' (shape 1 painted)', 'program': '\n'.join(paint_shape1(lines, key, info['group'], look, r))})
json.dump(items, open(out, 'w'), indent=1)
print(len(items), 'programs')
