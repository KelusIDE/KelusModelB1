"""Keep only training rows whose commands really work: rows with a `verify` field are run in a sandbox of their
fixture variant and dropped unless the command exits 0 and prints something (or changes files, for `state`).
Rows without `verify` pass through. Kaggle only.
    python verify.py IN.jsonl OUT.jsonl
"""
from collections import Counter
import json
from pathlib import Path
import sys

from sandbox import Sandbox


def main(src, dst):
    rows = [json.loads(line) for line in Path(src).read_text().splitlines()]
    boxes, kept, dropped, examples = {}, [], Counter(), []
    before = {}
    for row in rows:
        v = row.get('verify')
        if v:
            variant = v['variant']
            if variant not in boxes:
                boxes[variant] = Sandbox(variant)
                before[variant] = boxes[variant].run('true')['state']
            got = boxes[variant].run(v['command'])
            changed = got['state'] != before[variant]
            ok = got['code'] == 0 and (changed if v.get('check') == 'state' else bool(got['stdout'].strip()))
            if not ok:
                dropped[row.get('family', '?')] += 1
                if len(examples) < 40:
                    examples.append(dict(family=row.get('family'), command=v['command'], code=got['code'], stderr=got['stderr'][:200]))
                continue
        kept.append(row)
    for box in boxes.values():
        box.close()
    Path(dst).write_text(''.join(json.dumps(r) + '\n' for r in kept))
    print(json.dumps(dict(phase='verified', rows=len(rows), kept=len(kept), dropped=dict(dropped), examples=examples), indent=1), flush=True)
    checked = sum(1 for r in rows if r.get('verify'))
    if checked and sum(dropped.values()) > 0.1 * checked:
        raise SystemExit('more than 10% of checked training commands failed')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
