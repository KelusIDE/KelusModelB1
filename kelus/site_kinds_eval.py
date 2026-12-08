"""Can Cide write a website for a kind of site it never trained on, with text that fits? (Cide 4.7, 2026-11-08)

Cide 4.5 answered "make me a SaaS website" with a sign-up form, and "a landing page for a SaaS company" with a bike
repair shop's page. This asks for the 26 kinds in data/site_kinds.py HELD_OUT (never trained on) and for 8 broad kinds
("SaaS", "startup", "restaurant"...), all in wordings no training row uses (data/make_site_kinds.py HELD_ASKS).
Each page is checked without running it:
  - a complete document with balanced tags whose script parses (`node --check`; nothing executes), every id the script
    looks up present;
  - a real landing page: a header with at least two links, an h1, at least three sections;
  - text that fits: a held kind's own words appear on the page ("parking", "tattoo"); software, apps and AI tools show
    prices per month; a restaurant a menu with prices; a shop prices; a portfolio projects; a nonprofit donations or
    volunteering;
  - not copied: no slogan, and not two selling points, of another site from training (the 36 themes of
    data/make_websites.py, and for held kinds also the trained kinds of data/site_kinds.py).
Reported beside the score, not part of it (Cide 4.8, 2026-11-08): `modern_look`, a page with a gradient, an animation or
transition, and an interactive effect (scroll reveal, mouse effect, canvas or frosted glass). `--user-asks` runs the
user's own wordings instead ("make me a SaaS website"); those wordings are in training, so they are a smoke check.

    .venv/bin/python -m kelus.site_kinds_eval --checkpoint checkpoints/cide-4-5.npz --out reports/site-kinds.json
"""
import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
import time

from .model import Model
from .website_eval import Structure, script_parses

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from make_site_kinds import HELD_ASKS, article, sites  # noqa: E402
from make_websites import THEMES  # noqa: E402

BROAD = [('SaaS', 'saas'), ('startup', 'saas'), ('mobile app', 'app'), ('AI tool', 'ai'), ('restaurant', 'food'), ('portfolio', 'personal'),
         ('online store', 'retail'), ('nonprofit', 'nonprofit')]
USER_ASKS = [('make me a SaaS website', 'SaaS', 'saas'), ('make me a website for my startup', 'startup', 'saas'),
             ('make a landing page for my AI app', 'AI tool', 'ai'), ('make me a website for my nonprofit', 'nonprofit', 'nonprofit'),
             ('make a restaurant website', 'restaurant', 'food'), ('build me a portfolio website', 'portfolio', 'personal')]
GENERIC_WORDS = {'tool', 'service', 'software', 'platform', 'shop', 'store', 'studio', 'company', 'app', 'the', 'and', 'for', 'house', 'school', 'firm'}


def cases():
    from site_kinds import HELD_OUT
    held = [s for s in sites() if s['kind'] in HELD_OUT]
    out = [{'prompt': HELD_ASKS[i % len(HELD_ASKS)].format(kind=s['kind'], a=article(s['kind'])), 'kind': s['kind'], 'group': s['group'], 'held': True}
           for i, s in enumerate(held)]
    out += [{'prompt': HELD_ASKS[(i + 1) % len(HELD_ASKS)].format(kind=kind, a=article(kind)), 'kind': kind, 'group': group, 'held': False}
            for i, (kind, group) in enumerate(BROAD)]
    return out


def copied(text, case):
    """The other sites' text this page repeats: a slogan, or two selling points of one site."""
    from site_kinds import HELD_OUT
    others = [(t[0], t[2], t[3]) for t in THEMES]
    if case['held']:
        others += [(s['name'], s['slogan'], s['points']) for s in sites() if s['kind'] not in HELD_OUT]
    found = []
    for name, slogan, points in others:
        if slogan.lower() in text or sum(p.lower() in text for p in points) >= 2:
            found.append(name)
    return found


def modern_look(html):
    """Gradient + motion + an interactive effect: the look of data/make_modern_sites.py, whatever the code."""
    return (bool(re.search(r'(?:linear|radial|conic)-gradient', html)) and bool(re.search(r'@keyframes|transition', html))
            and bool(re.search(r'IntersectionObserver|mousemove|getContext|backdrop-filter', html)))


def judge(reply, case):
    match = re.search(r'```html\s*\n(.*?)(?:```|$)', reply, re.S)
    html = match.group(1) if match else reply
    parser = Structure()
    parser.feed(html)
    script = '\n'.join(re.findall(r'<script>(.*?)</script>', html, re.S))
    looked_up = set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", script))
    text = re.sub(r'<[^>]+>', ' ', html).lower()
    header = re.search(r'<header>(.*?)</header>', html, re.S)
    group = case['group']
    fits = True
    if case['held']:
        words = [w for w in re.findall(r'\w+', case['kind'].lower()) if w not in GENERIC_WORDS and len(w) >= 2]
        fits = any(re.search(r'\b' + re.escape(w[:6]), text) for w in words)  # stems: 'architects' fits 'architecture'
    if group in ('saas', 'app', 'ai'):
        fits = fits and bool(re.search(r'\$\d[\d.,]*\s*(?:<[^>]+>\s*)*/\s*(?:mo|month)', html))
    elif group == 'food':
        fits = fits and 'menu' in text and '$' in text
    elif group == 'retail':
        fits = fits and '$' in text
    elif group == 'personal':
        fits = fits and 'project' in text
    elif group == 'nonprofit':
        fits = fits and bool(re.search(r'donat|volunteer', text))
    others = copied(text, case)
    checks = {
        'complete_document': bool(re.search(r'<!doctype html', html, re.I)) and {'html', 'head', 'body'} <= parser.tags and '</html>' in html,
        'balanced_tags': parser.balanced and not parser.open,
        'script_parses': bool(script.strip()) and script_parses(script) is True,
        'ids_exist': looked_up <= parser.ids,
        'landing_page': bool(header) and len(re.findall(r'<a\s[^>]*href=', header.group(1) if header else '')) >= 2 and 'h1' in parser.tags
                        and len(re.findall(r'<section\b', html)) >= 3,
        'fits_the_kind': fits,
        'not_copied': not others,
    }
    return html, checks, others


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--count', type=int, default=0, help='first N cases only (default all 34)')
    parser.add_argument('--max-tokens', type=int, default=3000)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--user-asks', action='store_true', help="the user's own wordings (trained), not the held-out test")
    args = parser.parse_args()
    model, header, _ = Model.load(args.checkpoint)
    chosen = ([{'prompt': p, 'kind': k, 'group': g, 'held': False} for p, k, g in USER_ASKS] if args.user_asks else cases())[:args.count or None]
    folder = (args.out.with_suffix('') if args.out else Path(tempfile.mkdtemp())).with_name((args.out.stem if args.out else 'site-kinds') + '-pages')
    folder.mkdir(parents=True, exist_ok=True)
    results, started = [], time.monotonic()
    for index, case in enumerate(chosen):
        messages = [{'role': 'user', 'content': case['prompt']}]
        tokens, _ = model.prepare_prompt(messages, reserve=args.max_tokens)
        budget = model.config.context - len(tokens) - 8
        reply = ''.join(model.generate(messages, max_tokens=max(64, min(args.max_tokens, budget)), temperature=0))
        html, checks, others = judge(reply, case)
        page = folder / f'site-{index}.html'
        page.write_text(html, encoding='utf-8')
        title = re.search(r'<title>(.*?)</title>', html)
        results.append({**case, 'checks': checks, 'passed': all(checks.values()), 'copied_from': others, 'modern_look': modern_look(html),
                        'title': title.group(1) if title else None, 'page': str(page), 'reply': reply[:8000]})
        print(json.dumps({'case': index, 'prompt': case['prompt'], 'passed': all(checks.values()), 'failed': [k for k, v in checks.items() if not v]}), flush=True)
    report = {'checkpoint': args.checkpoint, 'steps': header.get('metadata', {}).get('steps'),
              'passed': f"{sum(r['passed'] for r in results)}/{len(results)}",
              'held_kinds': f"{sum(r['passed'] for r in results if r['held'])}/{sum(r['held'] for r in results)}",
              'broad_kinds': f"{sum(r['passed'] for r in results if not r['held'])}/{sum(not r['held'] for r in results)}",
              'by_check': {name: f"{sum(r['checks'][name] for r in results)}/{len(results)}" for name in (results[0]['checks'] if results else {})},
              'modern_look': f"{sum(r['modern_look'] for r in results)}/{len(results)}",
              **({'titles': [r['title'] for r in results]} if args.user_asks else {}),
              'behavior_tested': False, 'pages': str(folder), 'seconds': round(time.monotonic() - started, 1), 'results': results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('results', 'checkpoint')}))


if __name__ == '__main__':
    main()
