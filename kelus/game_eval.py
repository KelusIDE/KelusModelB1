"""Can Cide write a playable canvas arcade game in one HTML file? 24 held-out requests.

    .venv/bin/python -m kelus.game_eval --checkpoint training-runs/cide-qwen-v2/model --out reports/games.json
    .venv/bin/python -m kelus.game_eval --check-references   # the checks against small right answers, no model

"known" requests ask, in new words, for a kind of game data/make_games.py teaches (snake, paddle duel, brick breaker,
flap-through-gaps, space shooter, dodge, catch, platform jumper). "new" requests are kinds it never teaches, so passing
them means the habits carried over. No request here may be trained on: make_games.py drops any row with the same words.

Nothing a model writes is run here. Each reply's page is read: a complete document with balanced tags, a script that
parses (`node --check` only reads it), a <canvas> drawn with getContext('2d'), a game loop, keyboard input that uses the
keys the request asked for, a score that is shown, collision checks, a game over with a way to play again, every element
the script looks up by id present, and the words of that kind of game. Passing shows the parts are there, not that the
game plays well; pages are saved beside the report so a person can open them in a browser.
"""
import argparse
import json
from pathlib import Path
import re
import tempfile
import time

from .website_eval import Structure, script_parses

ARROWS = r"Arrow(Left|Right|Up|Down)|key(Code)?\s*===?\s*3[7-9]|keyCode\s*===?\s*40"
WASD = r"""['"](w|a|s|d|W|A|S|D|KeyW|KeyA|KeyS|KeyD)['"]|keyCode\s*===?\s*(87|65|83|68)"""
SPACE = r"""['"]( |Space|Spacebar)['"]|keyCode\s*===?\s*32"""
MOUSE = r"mousemove|pointermove|mousedown|pointerdown|['\"]click['\"]"

# (group, request, kind regexes that must all appear in the script, input regexes that must all appear)
TESTS = [
    ('known', 'Build me a snake game in one html file. Arrow keys steer, eating food makes you longer.',
     [r'snake', r'food|apple|fruit'], [ARROWS]),
    ('known', 'can you code a little worm-grows-when-it-eats game on a canvas? steer with WASD and show the score',
     [r'food|apple|fruit|pellet', r'grow|push|unshift|length'], [WASD]),
    ('known', 'I want a one-player tennis-style paddle game against the computer. W and S move my paddle, first to 7 wins.',
     [r'paddle', r'ball'], [WASD]),
    ('known', 'make a canvas game where two paddles hit a ball back and forth, me vs a computer opponent, up/down arrows',
     [r'paddle', r'ball'], [ARROWS]),
    ('known', 'Write a brick breaking game: paddle at the bottom, ball, rows of bricks, 3 lives, left and right arrow keys.',
     [r'brick', r'paddle', r'lives|life'], [ARROWS]),
    ('known', 'html5 game where you smash bricks with a bouncing ball and move the paddle with the mouse',
     [r'brick', r'ball'], [MOUSE]),
    ('known', 'make a game where a little bird flaps up when I press space and has to fly through gaps in pipes',
     [r'gravity|vy|velocity', r'pipe|gap|obstacle'], [SPACE]),
    ('known', 'Code a one-button flying game on a canvas: click or tap to flap, avoid the columns, count how many you pass.',
     [r'gravity|vy|velocity', r'pipe|column|gap|obstacle'], [MOUSE]),
    ('known', 'I need a space shooter: my ship moves left and right at the bottom, space fires lasers at enemies coming down.',
     [r'enem', r'bullet|laser|shot|projectile'], [ARROWS, SPACE]),
    ('known', 'arcade shooter in one file, A and D to move the ship, spacebar to shoot, aliens fall from the top, keep score',
     [r'enem|alien', r'bullet|laser|shot|projectile'], [WASD, SPACE]),
    ('known', 'Make a dodging game: blocks fall from the sky and I move left/right with the arrow keys to avoid them.',
     [r'fall|drop|vy|speed', r'block|obstacle|rock|enem'], [ARROWS]),
    ('known', 'canvas survival game, move a square around with WASD and dodge falling stuff, score is how long you last',
     [r'fall|drop|vy|speed', r'time|second|survive|elapsed'], [WASD]),
    ('known', 'Write a catching game: fruit falls and I move a basket with the arrow keys, bombs make me lose a life.',
     [r'basket|catcher|bucket', r'bomb|bad|danger'], [ARROWS]),
    ('known', 'make a game where eggs drop and you catch them in a bowl, mouse controls the bowl, 3 misses and it is over',
     [r'egg|item|drop', r'miss|lives|life'], [MOUSE]),
    ('known', 'Build a small platformer: run with arrow keys, jump with space, land on platforms, grab coins, reach the flag.',
     [r'gravity|vy|velocity', r'platform', r'coin'], [ARROWS, SPACE]),
    ('known', 'platform jumping game in html canvas using WASD (W jumps), collect gems and get to the goal',
     [r'gravity|vy|velocity', r'platform', r'gem|coin|collect'], [WASD]),
    ('new', 'Make a balloon popping game: balloons float up and I click them to pop them before they escape.',
     [r'balloon', r'pop|click|hit'], [MOUSE]),
    ('new', 'Code a car racing game with three lanes; left and right arrows switch lanes to avoid oncoming cars.',
     [r'lane', r'car|enem|obstacle'], [ARROWS]),
    ('new', 'whack-a-mole on a canvas: moles pop up in holes, click them for points, 30 second timer',
     [r'mole', r'hole', r'time|timer|second'], [MOUSE]),
    ('new', 'endless runner where my character jumps over obstacles with the space bar and the game keeps speeding up',
     [r'jump|gravity|vy', r'obstacle|cactus|block|enem', r'speed'], [SPACE]),
    ('new', 'top-down game: move with the arrow keys, collect coins, and avoid the ghosts that chase you',
     [r'coin|collect', r'ghost|enem|chase'], [ARROWS]),
    ('new', 'make a rock shooting space game where my ship rotates with left/right, thrusts with up, and fires with space',
     [r'angle|rotat|Math\.(cos|sin)', r'thrust|velocity|vx', r'rock|asteroid|meteor'], [ARROWS, SPACE]),
    ('new', 'a fishing game where a hook moves down when I press space and I reel in fish for points',
     [r'fish', r'hook|line'], [SPACE]),
    ('new', 'turret game: aim with the mouse, click to fire, shoot the targets flying across the screen',
     [r'angle|atan2|aim', r'target|enem'], [MOUSE]),
]
KEY_WORDS = {ARROWS: 'arrow keys', WASD: 'WASD', SPACE: 'space bar', MOUSE: 'mouse'}


def normal(text):
    """The words of a request, which is what training rows are compared to the test by."""
    return ' '.join(re.findall(r'[a-z0-9_]+', text.lower()))


def requests():
    return {normal(prompt) for _, prompt, _, _ in TESTS}


def judge(reply, kind, inputs):
    match = re.search(r'```html\s*\n(.*?)(?:```|$)', reply, re.S)
    html = match.group(1) if match else reply
    parser = Structure()
    parser.feed(html)
    script = '\n'.join(re.findall(r'<script[^>]*>(.*?)</script>', html, re.S))
    looked_up = set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", script))
    lowered = script.lower()
    checks = {
        'complete_document': bool(re.search(r'<!doctype html', html, re.I)) and {'html', 'head', 'body'} <= parser.tags and '</html>' in html,
        'balanced_tags': parser.balanced and not parser.open,
        'script_parses': bool(script.strip()) and script_parses(script) is True,
        'canvas': 'canvas' in parser.tags and bool(re.search(r"getContext\(\s*['\"]2d['\"]\s*\)", script)),
        'game_loop': bool(re.search(r'requestAnimationFrame|setInterval', script)),
        'controls': all(re.search(pattern, script) for pattern in inputs),
        'score_shown': 'score' in lowered and bool(re.search(r'fillText|textContent|innerText|innerHTML', script)),
        'collisions': bool(re.search(r'Math\.(hypot|sqrt)|\.x\s*[<>]=?[^;\n]*\.(x|w|width)|\.y\s*[<>]=?[^;\n]*\.(y|h|height)|'
                                     r'collid|collision|overlap|intersect|hit\w*\(', script)),
        'game_over_restart': bool(re.search(r'game\s*over|gameover|game_over|you (lose|lost|win|died)|crash', script, re.I))
                             and bool(re.search(r'restart|reset|again|startGame|newGame|init\w*\(', script, re.I)),
        'ids_exist': looked_up <= parser.ids,
        'kind': all(re.search(pattern, script, re.I) for pattern in kind),
    }
    return html, checks


def check_references():
    """A tiny right answer per request must pass, and an empty page must not."""
    bad = []
    for _, prompt, kind, inputs in TESTS:
        words = ' '.join(re.sub(r'\\.|[()|?^$\[\]{}+*]', ' ', p).split()[0] for p in kind)
        keys = {ARROWS: "e.key === 'ArrowLeft' || e.key === 'ArrowUp'", WASD: "e.key === 'w' || e.key === 'a'",
                SPACE: "e.key === ' '", MOUSE: "canvas.addEventListener('pointerdown', fire);"}
        handlers = ' '.join(f"if ({keys[i]}) move();" if i != MOUSE else keys[i] for i in inputs)
        page = f"""```html
<!DOCTYPE html><html><head><title>t</title></head><body><canvas id="game" width="400" height="300"></canvas><script>
const canvas = document.getElementById('game'); const ctx = canvas.getContext('2d');
let score = 0; const a = {{x: 1, y: 1, w: 5, h: 5}}; const b = {{x: 2, y: 2, w: 5, h: 5}};
// {words}
function move() {{}} function fire() {{}}
function hit(p, q) {{ return p.x < q.x + q.w && q.x < p.x + p.w; }}
document.addEventListener('keydown', (e) => {{ {handlers} if (e.key === 'r') restart(); }});
function restart() {{ score = 0; }}
function loop() {{ ctx.fillText('Score: ' + score, 10, 20); if (hit(a, b)) ctx.fillText('Game over', 50, 50); requestAnimationFrame(loop); }}
requestAnimationFrame(loop);
</script></body></html>
```"""
        _, checks = judge(page, kind, inputs)
        if not all(checks.values()):
            bad.append((prompt, {k: v for k, v in checks.items() if not v}))
    _, empty = judge('```html\n<!DOCTYPE html><html><head></head><body></body></html>\n```', TESTS[0][2], TESTS[0][3])
    print(f'{len(TESTS) - len(bad)}/{len(TESTS)} right answers pass; empty page fails: {not all(empty.values())}; '
          f'requests all different: {len(requests()) == len(TESTS)}')
    for row in bad:
        print('FAILS', row)
    return not bad and not all(empty.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint')
    parser.add_argument('--max-tokens', type=int, default=4000)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-references', action='store_true')
    args = parser.parse_args()
    if args.check_references:
        raise SystemExit(0 if check_references() else 1)
    from .model import Model
    model, header, _ = Model.load(args.checkpoint)
    folder = (args.out.with_suffix('') if args.out else Path(tempfile.mkdtemp())).with_name((args.out.stem if args.out else 'games') + '-pages')
    folder.mkdir(parents=True, exist_ok=True)
    started, results = time.monotonic(), []
    for index, (group, prompt, kind, inputs) in enumerate(TESTS):
        messages = [{'role': 'user', 'content': prompt}]
        tokens, _ = model.prepare_prompt(messages, reserve=args.max_tokens)
        budget = model.config.context - len(tokens) - 8
        reply = ''.join(model.generate(messages, max_tokens=max(64, min(args.max_tokens, budget)), temperature=0))
        html, checks = judge(reply, kind, inputs)
        page = folder / f'game-{index:02d}.html'
        page.write_text(html, encoding='utf-8')
        results.append({'group': group, 'prompt': prompt, 'inputs': [KEY_WORDS[i] for i in inputs], 'checks': checks,
                        'passed': all(checks.values()), 'page': str(page), 'reply': reply[:8000]})
    score = lambda rows: f"{sum(r['passed'] for r in rows)}/{len(rows)}"  # noqa: E731
    report = {'checkpoint': args.checkpoint, 'steps': header.get('metadata', {}).get('steps'), 'passed': score(results),
              **{group: score([r for r in results if r['group'] == group]) for group in ('known', 'new')},
              'by_check': {name: f"{sum(r['checks'][name] for r in results)}/{len(results)}" for name in results[0]['checks']},
              'behavior_tested': False, 'pages': str(folder), 'seconds': round(time.monotonic() - started, 1), 'results': results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('results', 'checkpoint')}))


if __name__ == '__main__':
    main()
