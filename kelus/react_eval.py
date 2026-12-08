"""Can Cide write React? (Cide 4.9, 2026-11-08)

The user asked whether Cide codes only HTML or React too; Cide 4.8 had 13 React rows in its data. This asks for 48 things
in wordings that no training row uses (data/make_react.py HELD_WRAPS and REACT_PAGE_HELD):
  - 30 widgets of kinds data/make_react.py trains on (todo list, modal, dropdown, fetch, carousel, cart, custom hooks,
    animated text...),
  - 6 widgets it never trains on (HELD_FAMILIES: star rating, password strength, stopwatch, pagination, copy button,
    character counter),
  - 4 asks for TypeScript,
  - 8 landing pages: 4 kinds held out of all website training (data/site_kinds.py HELD_OUT) and 4 broad kinds.
Nothing Cide writes is run. Each reply is checked statically:
  - a ```jsx/```tsx block that is complete (the fence closes) and parses with esbuild (data/check_jsx.mjs, a transform),
  - an `export default` component, every hook used is imported (or called as React.useX), every <Component> used is
    defined or imported, no HTML attributes (`class=`, `onclick=`, `<label for=`), a `key` on every list that returns JSX,
  - it fits the ask: words and APIs that the widget needs (a stopwatch clears its interval; a copy button uses
    navigator.clipboard; a fetch shows loading), TypeScript annotations when asked, and for pages a header with links, an
    h1, three or more sections, the kind's own words and prices or a menu where the kind needs them, no copied slogans.

    .venv/bin/python -m kelus.react_eval --checkpoint training-runs/cide-4-9-eval/s6000.npz --out training-runs/cide-4-9-eval/react-s6000.json
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from .model import Model

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_react import HELD_FAMILIES, HELD_WRAPS, HOOKS, REACT_PAGE_HELD  # noqa: E402
from make_site_kinds import article  # noqa: E402
from site_kinds import HELD_OUT  # noqa: E402

# (thing as asked, regexes that must all appear in the code)
WIDGETS = [
    ('todo list', [r'useState', r'\.map\(', r'<input', r'\.filter\(|done|completed']),
    ('counter', [r'useState', r'onClick', r'\+\s*1|\+\s*step|increment']),
    ('modal', [r'useState', r'onClose|setOpen\(\s*false|setIsOpen\(\s*false|setShow\(\s*false|close']),
    ('dropdown menu', [r'useState', r'\.map\(', r'onClick']),
    ('login form', [r'password', r'onSubmit', r'preventDefault']),
    ('search filter for a list', [r'\.filter\(', r'toLowerCase|includes', r'<input']),
    ('set of tabs', [r'useState', r'\.map\(', r'onClick']),
    ('FAQ accordion', [r'useState', r'onClick', r'\.map\(']),
    ('image carousel', [r'useState', r'<img', r'%|length']),
    ('dark mode toggle', [r'useState', r'dark', r'localStorage|classList|dataset|data-theme|className']),
    ('countdown timer', [r'setInterval|setTimeout', r'clearInterval|clearTimeout']),
    ('shopping cart', [r'reduce|total', r'add|remove', r'\.map\(']),
    ('calculator', [r'onClick', r'\+', r'useState']),
    ('tic-tac-toe game', [r'\.map\(', r'winner|Winner|lines|LINES']),
    ('quiz app', [r'score', r'useState', r'\.map\(']),
    ('sortable table', [r'\.sort\(', r'<table|<th']),
    ('useLocalStorage hook', [r'function useLocalStorage|const useLocalStorage', r'localStorage\.getItem', r'localStorage\.setItem']),
    ('useDebounce hook', [r'function useDebounce|const useDebounce', r'setTimeout', r'clearTimeout']),
    ('toast notification system', [r'setTimeout', r'\.filter\(', r'\.map\(']),
    ('navbar with a hamburger menu', [r'useState', r'onClick', r'<nav|<header']),
    ('multi-step form', [r'step', r'[Nn]ext', r'[Bb]ack|[Pp]rev']),
    ('image upload with a preview', [r'type=["\']file', r'createObjectURL|FileReader']),
    ('weather card', [r'°|temp']),
    ('component that fetches users from an API', [r'fetch\(', r'useEffect', r'[Ll]oading', r'\.map\(']),
    ('blur text animation', [r'blur', r'split|\.map\(']),
    ('count up animation', [r'requestAnimationFrame|setInterval', r'useEffect']),
    ('spotlight card that follows the mouse', [r'onMouseMove|mousemove', r'clientX']),
    ('typewriter effect', [r'setTimeout|setInterval', r'slice\(|substring\(']),
    ('particles background', [r'getContext', r'requestAnimationFrame|setInterval']),
    ('infinite logo marquee', [r'\.map\(', r'@keyframes|animation']),
]
NEW = {
    'star rating': [r'★|☆|[Ss]tar', r'onClick', r'rating|value|score', r'\.map\(|Array'],
    'password strength meter': [r'password', r'strength|score|[Ww]eak|[Ss]trong', r'length|test\('],
    'stopwatch': [r'setInterval', r'clearInterval', r'[Rr]eset', r'[Ss]tart'],
    'pagination': [r'[Pp]age', r'slice\(', r'setPage|setCurrent|[Nn]ext|[Pp]rev'],
    'copy to clipboard button': [r'navigator\.clipboard', r'[Cc]opied'],
    'character counter': [r'length', r'<textarea|<input', r'max|limit|remaining|[Ll]eft'],
}
TS_WIDGETS = ['todo list', 'login form', 'modal', 'component that fetches users from an API']
PAGE_KINDS = [('parking app', 'app', True), ('tattoo studio', 'local', True), ('climbing gym', 'health', True), ('wildlife sanctuary', 'nonprofit', True),
              ('SaaS', 'saas', False), ('restaurant', 'food', False), ('portfolio', 'personal', False), ('nonprofit', 'nonprofit', False)]


def cases():
    out = []
    for i, (thing, needs) in enumerate(WIDGETS):
        out.append({'prompt': HELD_WRAPS[i % len(HELD_WRAPS)].format(a=article(thing), thing=thing), 'part': 'widget', 'thing': thing, 'needs': needs})
    for i, thing in enumerate(HELD_FAMILIES):
        out.append({'prompt': HELD_WRAPS[(i + 1) % len(HELD_WRAPS)].format(a=article(thing), thing=thing), 'part': 'new widget', 'thing': thing, 'needs': NEW[thing]})
    for i, thing in enumerate(TS_WIDGETS):
        needs = dict(WIDGETS)[thing]
        out.append({'prompt': HELD_WRAPS[(i + 2) % len(HELD_WRAPS)].format(a=article(thing), thing=thing) + ' Use TypeScript.', 'part': 'typescript', 'thing': thing, 'needs': needs})
    for i, (kind, group, held) in enumerate(PAGE_KINDS):
        assert not held or kind in HELD_OUT, kind
        out.append({'prompt': REACT_PAGE_HELD[i % len(REACT_PAGE_HELD)].format(a=article(kind), kind=kind), 'part': 'page', 'thing': kind, 'group': group, 'held': held})
    return out


def parses(code, loader):
    done = subprocess.run(['node', str(ROOT / 'data/check_jsx.mjs')], input=json.dumps({'id': 0, 'code': code, 'loader': loader}) + '\n',
                          capture_output=True, text=True, timeout=120)
    try:
        result = json.loads(done.stdout.splitlines()[0])
    except (IndexError, json.JSONDecodeError):
        return False, (done.stderr or 'no output')[:200]
    return result['ok'], result.get('error')


def judge(reply, case):
    blocks = re.findall(r'```(jsx|tsx|javascript|js|typescript|ts|react)?[ \t]*\n(.*?)(```|$)', reply, re.S)
    code_blocks = [(lang or '', code, end) for lang, code, end in blocks if re.search(r'<[A-Za-z>]|from [\'"]react[\'"]', code)]
    css = '\n'.join(c for lang, c, _ in re.findall(r'```(css)\n(.*?)(```|$)', reply, re.S))
    if not code_blocks:
        return '', {'react_code': False}, None
    lang, code, end = max(code_blocks, key=lambda b: len(b[1]))
    loader = 'tsx' if lang in ('tsx', 'typescript', 'ts') or re.search(r':\s*(string|number|boolean)\b|\binterface\s+\w+|\btype\s+\w+\s*=', code) else 'jsx'
    ok, error = parses(code, loader)
    imported = set()
    for clause in re.findall(r'import\s+(.*?)\s+from\s+[\'"][^\'"]+[\'"]', code):
        imported |= {w for w in re.findall(r'\b(?!type\b|as\b)[A-Za-z_]\w*', clause)}
    defined = set(re.findall(r'(?:function|const|class|let|var)\s+([A-Z]\w*)', code)) | imported
    hooks_ok = all(h in imported or re.search(r'function\s+' + h + r'\b', code) for h in HOOKS if re.search(r'(?<![.\w])' + h + r'\s*[(<]', code))
    tags = set(re.findall(r'(?<![\w.])<([A-Z]\w*)[\s/>.]', code)) - {'React'}
    jsx_maps = len(re.findall(r'\.map\(\s*(?:\([^)]*\)|\w+)\s*=>\s*\(?\s*<', code))
    whole = code + '\n' + css
    checks = {
        'react_code': True,
        'complete': end == '```',
        'parses': ok,
        'component': bool(re.search(r'export\s+default', code)),
        'hooks_imported': hooks_ok,
        'components_defined': tags <= defined,
        'jsx_attributes': not (re.search(r'<[a-z][^>]*\sclass=', code) or re.search(r'\sonclick=', code) or re.search(r'<label[^>]*\sfor=', code)),
        'list_keys': jsx_maps <= len(re.findall(r'\bkey=', code)),
    }
    if case['part'] == 'page':
        checks['page'] = (bool(re.search(r'<header|<Header', code)) and len(re.findall(r'href=|href:', code)) >= 2 and bool(re.search(r'<h1', code))
                          and len(re.findall(r'<section\b|<Section\b', code)) >= 3)
        text = whole.lower()
        fits = True
        if case['held']:
            words = [w for w in re.findall(r'\w+', case['thing'].lower()) if w not in {'app', 'studio', 'gym', 'the', 'and'} and len(w) >= 2]
            fits = any(re.search(r'\b' + re.escape(w[:6]), text) for w in words)
        group = case['group']
        if group in ('saas', 'app', 'ai'):
            fits = fits and '/mo' in text
        elif group == 'food':
            fits = fits and 'menu' in text and '$' in text
        elif group == 'personal':
            fits = fits and 'project' in text
        elif group == 'nonprofit':
            fits = fits and bool(re.search(r'donat|volunteer', text))
        checks['fits'] = fits
    else:
        checks['fits'] = all(re.search(n, whole) for n in case['needs'])
        if case['part'] == 'typescript':
            checks['typescript'] = loader == 'tsx'
    return code, checks, error


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--count', type=int, default=0, help='first N cases only (default all 48)')
    parser.add_argument('--max-tokens', type=int, default=4000, help="the site's limit for Cide")
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    model, header, _ = Model.load(args.checkpoint)
    chosen = cases()[:args.count or None]
    folder = (args.out.with_suffix('') if args.out else Path(tempfile.mkdtemp())).with_name((args.out.stem if args.out else 'react') + '-code')
    folder.mkdir(parents=True, exist_ok=True)
    results, started = [], time.monotonic()
    for index, case in enumerate(chosen):
        messages = [{'role': 'user', 'content': case['prompt']}]
        tokens, _ = model.prepare_prompt(messages, reserve=args.max_tokens)
        budget = model.config.context - len(tokens) - 8
        reply = ''.join(model.generate(messages, max_tokens=max(64, min(args.max_tokens, budget)), temperature=0))
        code, checks, error = judge(reply, case)
        (folder / f'case-{index}.txt').write_text(code, encoding='utf-8')  # saved for reading, never run
        passed = all(checks.values())
        results.append({k: v for k, v in case.items() if k != 'needs'} | {'checks': checks, 'passed': passed, 'parse_error': error, 'reply': reply[:9000]})
        print(json.dumps({'case': index, 'part': case['part'], 'thing': case['thing'], 'passed': passed, 'failed': [k for k, v in checks.items() if not v]}), flush=True)
    parts = ['widget', 'new widget', 'typescript', 'page']
    names = sorted({k for r in results for k in r['checks']})
    report = {'checkpoint': args.checkpoint, 'steps': header.get('metadata', {}).get('steps'),
              'passed': f"{sum(r['passed'] for r in results)}/{len(results)}",
              **{p.replace(' ', '_'): f"{sum(r['passed'] for r in results if r['part'] == p)}/{sum(r['part'] == p for r in results)}" for p in parts},
              'by_check': {n: f"{sum(r['checks'].get(n, False) for r in results if n in r['checks'])}/{sum(n in r['checks'] for r in results)}" for n in names},
              'behavior_tested': False, 'code': str(folder), 'seconds': round(time.monotonic() - started, 1), 'results': results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('results', 'checkpoint')}))


if __name__ == '__main__':
    main()
