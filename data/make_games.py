"""games-v1: canvas arcade games in one HTML file, for Cide (2026-11-28, user: "lets work on kani making a game").

Eight kinds of game, each written here as a template with many options, so Cide learns how such a game is put together
rather than one copy: snake, paddle duel (player vs computer), brick breaker, sky hopper (flap through gaps), space
shooter, dodge, catch, platform jumper. Every game has a start screen, a game loop on requestAnimationFrame, keyboard
controls (arrow keys, WASD or both), pause (P), game over and play again (R / Enter / Space), a score on the canvas and
optional parts a request can ask for: best score (kept in localStorage behind try/catch, as the site's sandboxed preview
blocks storage), on-screen touch buttons, sound beeps (Web Audio), levels that speed up, mouse control, colors, size,
speed and lives. Game titles are our own; requests that name a famous game get an original game of that kind.

Templates are ours, so they may be run: --check opens a sample of them in headless Chrome (offscreen) with a timer-driven
requestAnimationFrame, presses keys for a few seconds and fails on any script error or a game that never starts.
Requests in kelus.game_eval are never trained on (rows with the same words are dropped).

    python3 -I data/make_games.py            # writes data/games-v1.jsonl
    python3 -I data/make_games.py --check    # + browser check of 6 games of each kind
"""
import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kelus.game_eval import normal, requests as held_requests  # noqa: E402

OUT = ROOT / 'data' / 'games-v1.jsonl'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'

THEMES = {
    'neon': dict(bg='#0b0d1a', fg='#f5f7ff', accent='#00e5ff', accent2='#ff3df2', danger='#ff4d4d', dim='#2a2f4a'),
    'retro green': dict(bg='#081c08', fg='#b8ffb0', accent='#39ff14', accent2='#d4ff5a', danger='#ff6b3d', dim='#1d3a1d'),
    'pastel': dict(bg='#fdf6f0', fg='#4a4458', accent='#8ecae6', accent2='#f4a6c1', danger='#e76f51', dim='#e7dff0'),
    'ocean': dict(bg='#06283d', fg='#e8f6ff', accent='#47b5ff', accent2='#ffd166', danger='#ef476f', dim='#123a55'),
    'sunset': dict(bg='#2b1331', fg='#ffeede', accent='#ff9f1c', accent2='#ffbf69', danger='#e71d36', dim='#4a2450'),
    'forest': dict(bg='#14261c', fg='#eef5e9', accent='#7bc950', accent2='#f2c14e', danger='#d1495b', dim='#25402f'),
    'candy': dict(bg='#fff0f6', fg='#5a189a', accent='#ff5ca8', accent2='#3bceac', danger='#ee4266', dim='#ffd6e8'),
    'mono': dict(bg='#111111', fg='#f2f2f2', accent='#ffffff', accent2='#bbbbbb', danger='#ff5555', dim='#2b2b2b'),
    'lava': dict(bg='#1a0a00', fg='#fff1e0', accent='#ff6a00', accent2='#ffd000', danger='#ff1e56', dim='#3b1a05'),
    'ice': dict(bg='#eaf6ff', fg='#16324f', accent='#2a9df4', accent2='#7c4dff', danger='#e63946', dim='#cfe8fb'),
}
THEME_WORDS = {'neon': ['neon', 'neon colors', 'a dark neon look'], 'retro green': ['retro green', 'an old green terminal look'],
               'pastel': ['pastel', 'soft pastel colors'], 'ocean': ['ocean blue', 'an ocean theme'],
               'sunset': ['sunset', 'warm sunset colors'], 'forest': ['forest green', 'a forest theme'],
               'candy': ['candy', 'bright candy colors'], 'mono': ['black and white', 'monochrome'],
               'lava': ['lava', 'fiery orange colors'], 'ice': ['icy blue', 'an ice theme']}

KINDS = {
    'snake': dict(titles=['Snake Trail', 'Hungry Snake', 'Pixel Python', 'Noodle Run', 'Slither Grid'],
                  names=['a snake game', 'a classic snake game', 'a snake game where the snake grows when it eats',
                         'the snake game', 'a grid snake game with food to eat', 'a snake that eats apples and gets longer'],
                  sizes=[(600, 400), (480, 480), (640, 480), (400, 400)], moves=('left', 'right', 'up', 'down'), lives=False),
    'paddle': dict(titles=['Paddle Duel', 'Rally Court', 'Neon Volley', 'Bounce Duel', 'Table Tennis Mini'],
                   names=['a paddle and ball game against the computer', 'a table tennis style game vs the computer',
                          'a two paddle game where I play the computer', 'a game like pong', 'a ping pong game against an AI paddle'],
                   sizes=[(640, 400), (600, 400), (720, 420)], moves=('up', 'down'), lives=False),
    'bricks': dict(titles=['Brick Smash', 'Block Buster', 'Wall Breaker', 'Brick Storm', 'Crack the Wall'],
                   names=['a brick breaker game', 'a game like breakout', 'a game where a ball breaks rows of bricks',
                          'a brick breaking game with a paddle', 'an arkanoid style brick game'],
                   sizes=[(480, 600), (600, 480), (640, 480)], moves=('left', 'right'), lives=True),
    'hopper': dict(titles=['Sky Hopper', 'Flap Dash', 'Wing Ding', 'Gap Glider', 'Puff Bird'],
                   names=['a flappy bird style game', 'a game where a bird flaps through gaps in pipes',
                          'a one button flying game through pipes', 'a tap to fly game that dodges pillars',
                          'a game like flappy bird'],
                   sizes=[(400, 600), (480, 640), (420, 600)], moves=('up',), lives=False),
    'shooter': dict(titles=['Star Defender', 'Nova Blaster', 'Orbit Guard', 'Comet Patrol', 'Pixel Raiders'],
                    names=['a space shooter game', 'a game like space invaders', 'a shooter where enemies come down from the top',
                           'an arcade space shooting game', 'a game where my ship shoots falling aliens'],
                    sizes=[(480, 640), (600, 600), (640, 480)], moves=('left', 'right'), lives=True),
    'dodge': dict(titles=['Block Rain', 'Dodge Storm', 'Falling Skies', 'Sidestep', 'Meteor Dodge'],
                  names=['a dodging game where blocks fall', 'a game where I dodge falling blocks',
                         'a survival game dodging things that fall from the sky', 'an avoid the falling rocks game'],
                  sizes=[(480, 600), (600, 400), (400, 600)], moves=('left', 'right'), lives=False),
    'catch': dict(titles=['Fruit Catch', 'Basket Rush', 'Catch & Dash', 'Falling Feast', 'Star Catcher'],
                  names=['a catching game with a basket', 'a game where I catch falling fruit', 'a catch the falling items game',
                         'a basket game that catches fruit and avoids bombs'],
                  sizes=[(480, 600), (600, 450), (640, 480)], moves=('left', 'right'), lives=True),
    'platform': dict(titles=['Pixel Peaks', 'Coin Climber', 'Jump Quest', 'Ledge Runner', 'Sky Steps'],
                     names=['a platformer game', 'a platform jumping game', 'a simple mario style platformer',
                            'a 2d platformer with coins and a goal flag', 'a jump and run game with platforms'],
                     sizes=[(640, 400), (720, 420), (600, 400)], moves=('left', 'right', 'up'), lives=True),
}
CONTROL_KEYS = {
    'arrows': {'left': ['ArrowLeft'], 'right': ['ArrowRight'], 'up': ['ArrowUp'], 'down': ['ArrowDown']},
    'wasd': {'left': ['a'], 'right': ['d'], 'up': ['w'], 'down': ['s']},
    'both': {'left': ['ArrowLeft', 'a'], 'right': ['ArrowRight', 'd'], 'up': ['ArrowUp', 'w'], 'down': ['ArrowDown', 's']},
}
CONTROL_WORDS = {'arrows': ['the arrow keys', 'arrow keys', 'the arrows'], 'wasd': ['WASD', 'the WASD keys', 'W A S D'],
                 'both': ['arrow keys or WASD', 'both WASD and the arrow keys']}


# ------------------------------------------------------------------------------------------------- shared game shell
def shell_top(o):
    keys = {d: CONTROL_KEYS[o['controls']][d] for d in KINDS[o['kind']]['moves']}
    lines = [
        "const canvas = document.getElementById('game');",
        "const ctx = canvas.getContext('2d');",
        'const W = canvas.width;',
        'const H = canvas.height;',
        'const C = ' + json.dumps(o['colors']).replace('":', '": ').replace(',"', ', "') + ';',
        f"const TITLE = {json.dumps(o['title'])};",
    ]
    if KINDS[o['kind']]['lives']:
        lines.append(f"const START_LIVES = {o['lives']};")
    lines += [
        f'const KEYS = {json.dumps(keys)};',
        '',
        "let state = 'start'; // start, playing, paused, over",
        'let score = 0;',
        'let level = 1;',
        "let message = '';",
    ]
    if KINDS[o['kind']]['lives']:
        lines.append('let lives = START_LIVES;')
    if 'best' in o['extras']:
        lines.append('let best = loadBest();')
    lines.append('const held = { ' + ', '.join(f'{d}: false' for d in KINDS[o['kind']]['moves']) + ' };')
    return '\n'.join(lines)


def shell_helpers(o):
    parts = ['''function rand(min, max) {
  return min + Math.random() * (max - min);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function hit(a, b) {
  return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}''']
    if 'best' in o['extras']:
        parts.append(f'''function loadBest() {{
  try {{
    return Number(localStorage.getItem({json.dumps(o['slug'] + '-best')})) || 0;
  }} catch (error) {{
    return 0; // storage can be blocked (private mode, sandboxed previews)
  }}
}}

function saveBest() {{
  try {{
    localStorage.setItem({json.dumps(o['slug'] + '-best')}, String(best));
  }} catch (error) {{
    // the best score just isn't kept
  }}
}}''')
    if 'sound' in o['extras']:
        parts.append('''let audio = null;

function beep(frequency, seconds) {
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const tone = audio.createOscillator();
    const gain = audio.createGain();
    tone.frequency.value = frequency;
    gain.gain.setValueAtTime(0.08, audio.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + seconds);
    tone.connect(gain).connect(audio.destination);
    tone.start();
    tone.stop(audio.currentTime + seconds);
  } catch (error) {
    // no sound available
  }
}''')
    else:
        parts.append('function beep() {}')
    hud = ['function updateHud() {', "  document.getElementById('score').textContent = score;"]
    if KINDS[o['kind']]['lives']:
        hud.append("  document.getElementById('lives').textContent = lives;")
    if 'best' in o['extras']:
        hud.append("  document.getElementById('best').textContent = best;")
    hud.append('}')
    parts.append('\n'.join(hud))
    parts.append(f'''function addScore(points) {{
  score += points;
  updateHud();
}}

function startGame() {{
  score = 0;
  level = 1;{chr(10) + '  lives = START_LIVES;' if KINDS[o['kind']]['lives'] else ''}
  message = '';
  reset();
  state = 'playing';
  updateHud();
}}

function endGame(text) {{
  state = 'over';
  message = text;{chr(10) + '  if (score > best) {' + chr(10) + '    best = score;' + chr(10) + '    saveBest();' + chr(10) + '  }' if 'best' in o['extras'] else ''}
  beep(140, 0.4);
  updateHud();
}}''')
    return '\n\n'.join(parts)


def shell_input(o):
    start_keys = "key === ' ' || key === 'Enter'"
    lines = [f'''function keyName(event) {{
  return event.key.length === 1 ? event.key.toLowerCase() : event.key;
}}

function directionOf(key) {{
  for (const direction in KEYS) {{
    if (KEYS[direction].includes(key)) return direction;
  }}
  return null;
}}

document.addEventListener('keydown', (event) => {{
  const key = keyName(event);
  const direction = directionOf(key);
  if (direction) {{
    event.preventDefault();
    held[direction] = true;
    if (state === 'playing') turn(direction);
  }}
  if ({start_keys}) {{
    event.preventDefault();
    if (state === 'start' || state === 'over') startGame();
    else if (state === 'playing') action();
  }}
  if (key === 'p' && (state === 'playing' || state === 'paused')) {{
    state = state === 'playing' ? 'paused' : 'playing';
  }}
  if (key === 'r' && state !== 'start') startGame();
}});

document.addEventListener('keyup', (event) => {{
  const direction = directionOf(keyName(event));
  if (direction) held[direction] = false;
}});

canvas.addEventListener('pointerdown', (event) => {{
  if (state === 'start' || state === 'over') startGame();
  else if (state === 'playing') action(event);
}});''']
    if 'mouse' in o['extras']:
        lines.append('''canvas.addEventListener('pointermove', (event) => {
  const box = canvas.getBoundingClientRect();
  pointerX = (event.clientX - box.left) * (W / box.width);
});''')
    if 'touch' in o['extras']:
        lines.append('''document.querySelectorAll('[data-hold]').forEach((button) => {
  const direction = button.dataset.hold;
  const press = (event) => {
    event.preventDefault();
    held[direction] = true;
    if (state === 'playing') turn(direction);
  };
  const release = () => { held[direction] = false; };
  button.addEventListener('pointerdown', press);
  button.addEventListener('pointerup', release);
  button.addEventListener('pointerleave', release);
});

document.getElementById('action-button').addEventListener('click', () => {
  if (state === 'start' || state === 'over') startGame();
  else if (state === 'playing') action();
});''')
    return '\n\n'.join(lines)


def shell_draw(o, how_to):
    center = 'W / 2'
    return f'''function overlay(title, lines) {{
  ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#ffffff';
  ctx.textAlign = 'center';
  ctx.font = 'bold 32px system-ui, sans-serif';
  ctx.fillText(title, {center}, H / 2 - 30);
  ctx.font = '16px system-ui, sans-serif';
  lines.forEach((line, index) => ctx.fillText(line, {center}, H / 2 + 10 + index * 24));
  ctx.textAlign = 'left';
}}

function draw() {{
  ctx.fillStyle = C.bg;
  ctx.fillRect(0, 0, W, H);
  drawGame();
  ctx.fillStyle = C.fg;
  ctx.font = 'bold 18px system-ui, sans-serif';
  ctx.fillText(hudText(), 12, 26);
  if (state === 'start') overlay(TITLE, [{json.dumps(how_to)}, 'Press Space, Enter or click to start']);
  if (state === 'paused') overlay('Paused', ['Press P to keep playing']);
  if (state === 'over') overlay('Game over', [message, 'Score: ' + score, 'Press R, Space or click to play again']);
}}

let last = performance.now();

function loop(now) {{
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (state === 'playing') update(dt);
  draw();
  requestAnimationFrame(loop);
}}

reset();
updateHud();
requestAnimationFrame(loop);'''


def hud_text(o, extra=''):
    parts = ["'Score: ' + score"]
    if extra:
        parts.append(extra)
    if KINDS[o['kind']]['lives']:
        parts.append("'Lives: ' + lives")
    if 'levels' in o['extras']:
        parts.append("'Level: ' + level")
    return 'function hudText() {\n  return ' + " + '   ' + ".join(parts) + ';\n}'


# ------------------------------------------------------------------------------------------------------ the games
def snake(o):
    step = {'slow': 0.16, 'normal': 0.11, 'fast': 0.075}[o['speed']]
    cell = 20
    edge = ('''  head.x = (head.x + COLS) % COLS;
  head.y = (head.y + ROWS) % ROWS;''' if 'wrap' in o['extras'] else '''  if (head.x < 0 || head.y < 0 || head.x >= COLS || head.y >= ROWS) {
    endGame('You hit the wall');
    return;
  }''')
    faster = '\n    stepTime = Math.max(0.05, stepTime * 0.96);' if 'levels' in o['extras'] else ''
    level_up = "\n    if (score % 5 === 0) level += 1;" if 'levels' in o['extras'] else ''
    js = f'''const CELL = {cell};
const COLS = Math.floor(W / CELL);
const ROWS = Math.floor(H / CELL);
const START_STEP = {step}; // seconds per move
const TURNS = {{ left: {{ x: -1, y: 0 }}, right: {{ x: 1, y: 0 }}, up: {{ x: 0, y: -1 }}, down: {{ x: 0, y: 1 }} }};
let snake = [];
let direction = TURNS.right;
let nextDirection = TURNS.right;
let food = {{ x: 0, y: 0 }};
let timer = 0;
let stepTime = START_STEP;

function reset() {{
  const x = Math.floor(COLS / 2);
  const y = Math.floor(ROWS / 2);
  snake = [{{ x, y }}, {{ x: x - 1, y }}, {{ x: x - 2, y }}];
  direction = TURNS.right;
  nextDirection = TURNS.right;
  timer = 0;
  stepTime = START_STEP;
  placeFood();
}}

function placeFood() {{
  do {{
    food = {{ x: Math.floor(Math.random() * COLS), y: Math.floor(Math.random() * ROWS) }};
  }} while (snake.some((part) => part.x === food.x && part.y === food.y));
}}

function turn(name) {{
  const wanted = TURNS[name];
  // no turning straight back into your own body
  if (wanted.x !== -direction.x || wanted.y !== -direction.y) nextDirection = wanted;
}}

function action() {{}}

function update(dt) {{
  timer += dt;
  if (timer < stepTime) return;
  timer -= stepTime;
  direction = nextDirection;
  const head = {{ x: snake[0].x + direction.x, y: snake[0].y + direction.y }};
{edge}
  const eating = head.x === food.x && head.y === food.y;
  const body = eating ? snake : snake.slice(0, -1);
  if (body.some((part) => part.x === head.x && part.y === head.y)) {{
    endGame('You ran into yourself');
    return;
  }}
  snake.unshift(head);
  if (eating) {{
    addScore(1);{level_up}{faster}
    beep(660, 0.08);
    if (snake.length >= COLS * ROWS) {{
      endGame('You filled the whole board!');
      return;
    }}
    placeFood();
  }} else {{
    snake.pop();
  }}
}}

function drawGame() {{
  ctx.fillStyle = C.dim;
  for (let x = 0; x < COLS; x++) {{
    for (let y = 0; y < ROWS; y++) {{
      if ((x + y) % 2 === 0) ctx.fillRect(x * CELL, y * CELL, CELL, CELL);
    }}
  }}
  ctx.fillStyle = C.accent2;
  ctx.beginPath();
  ctx.arc(food.x * CELL + CELL / 2, food.y * CELL + CELL / 2, CELL / 2 - 2, 0, Math.PI * 2);
  ctx.fill();
  snake.forEach((part, index) => {{
    ctx.fillStyle = index === 0 ? C.fg : C.accent;
    ctx.fillRect(part.x * CELL + 1, part.y * CELL + 1, CELL - 2, CELL - 2);
  }});
}}

{hud_text(o)}'''
    return js, 'Steer the snake and eat the food'


def paddle(o):
    ball = {'slow': 260, 'normal': 340, 'fast': 430}[o['speed']]
    ai = {'easy': 200, 'normal': 280, 'hard': 380}[o['difficulty']]
    js = f'''const PADDLE_W = 12;
const PADDLE_H = 80;
const PADDLE_SPEED = 380;
const AI_SPEED = {ai}; // how fast the computer paddle can move
const BALL_SIZE = 12;
const BALL_SPEED = {ball};
const MAX_SPEED = 820;
const WIN_SCORE = {o['win']};
let player = {{ x: 0, y: 0, w: PADDLE_W, h: PADDLE_H }};
let computer = {{ x: 0, y: 0, w: PADDLE_W, h: PADDLE_H }};
let ball = {{ x: 0, y: 0, w: BALL_SIZE, h: BALL_SIZE, vx: 0, vy: 0 }};
let computerScore = 0;

function reset() {{
  player = {{ x: 24, y: H / 2 - PADDLE_H / 2, w: PADDLE_W, h: PADDLE_H }};
  computer = {{ x: W - 24 - PADDLE_W, y: H / 2 - PADDLE_H / 2, w: PADDLE_W, h: PADDLE_H }};
  computerScore = 0;
  serve(1);
}}

function serve(side) {{
  const angle = rand(-0.5, 0.5);
  ball = {{ x: W / 2 - BALL_SIZE / 2, y: H / 2 - BALL_SIZE / 2, w: BALL_SIZE, h: BALL_SIZE,
           vx: side * BALL_SPEED * Math.cos(angle), vy: BALL_SPEED * Math.sin(angle) }};
}}

function turn() {{}}

function action() {{}}

function bounceOff(paddle, side) {{
  // side 1: the ball leaves to the right (player's paddle); -1: to the left (computer's)
  if (!hit(ball, paddle) || Math.sign(ball.vx) === side) return;
  const offset = (ball.y + BALL_SIZE / 2 - (paddle.y + PADDLE_H / 2)) / (PADDLE_H / 2);
  const speed = Math.min(MAX_SPEED, Math.hypot(ball.vx, ball.vy) * 1.06);
  const angle = clamp(offset, -1, 1) * 0.9;
  ball.vx = side * speed * Math.cos(angle);
  ball.vy = speed * Math.sin(angle);
  ball.x = side === 1 ? paddle.x + PADDLE_W : paddle.x - BALL_SIZE;
  beep(520, 0.05);
}}

function update(dt) {{
  if (held.up) player.y -= PADDLE_SPEED * dt;
  if (held.down) player.y += PADDLE_SPEED * dt;
  player.y = clamp(player.y, 0, H - PADDLE_H);
  const target = ball.y + BALL_SIZE / 2 - PADDLE_H / 2;
  computer.y += clamp(target - computer.y, -AI_SPEED * dt, AI_SPEED * dt);
  computer.y = clamp(computer.y, 0, H - PADDLE_H);

  ball.x += ball.vx * dt;
  ball.y += ball.vy * dt;
  if (ball.y < 0) {{
    ball.y = 0;
    ball.vy = Math.abs(ball.vy);
  }}
  if (ball.y + BALL_SIZE > H) {{
    ball.y = H - BALL_SIZE;
    ball.vy = -Math.abs(ball.vy);
  }}
  bounceOff(player, 1);
  bounceOff(computer, -1);

  if (ball.x + BALL_SIZE < 0) {{
    computerScore += 1;
    updateHud();
    if (computerScore >= WIN_SCORE) {{
      endGame('The computer wins ' + computerScore + ' to ' + score);
      return;
    }}
    serve(1);
  }}
  if (ball.x > W) {{
    addScore(1);
    beep(880, 0.12);
    if (score >= WIN_SCORE) {{
      endGame('You win ' + score + ' to ' + computerScore + '!');
      return;
    }}
    serve(-1);
  }}
}}

function drawGame() {{
  ctx.fillStyle = C.dim;
  for (let y = 0; y < H; y += 24) ctx.fillRect(W / 2 - 2, y, 4, 12);
  ctx.fillStyle = C.accent;
  ctx.fillRect(player.x, player.y, PADDLE_W, PADDLE_H);
  ctx.fillStyle = C.accent2;
  ctx.fillRect(computer.x, computer.y, PADDLE_W, PADDLE_H);
  ctx.fillStyle = C.fg;
  ctx.fillRect(ball.x, ball.y, BALL_SIZE, BALL_SIZE);
  ctx.font = 'bold 40px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(score, W / 2 - 60, 80);
  ctx.fillText(computerScore, W / 2 + 60, 80);
  ctx.textAlign = 'left';
}}

function hudText() {{
  return 'You vs computer, first to ' + WIN_SCORE;
}}'''
    return js, 'Move your paddle and get the ball past the computer'


def bricks(o):
    ball = {'slow': 280, 'normal': 340, 'fast': 420}[o['speed']]
    rows, cols = o['rows'], o['cols']
    mouse = '''  if (pointerX !== null) paddle.x = pointerX - paddle.w / 2;
''' if 'mouse' in o['extras'] else ''
    cleared = ('''    level += 1;
    buildBricks();
    resetBall();
    beep(990, 0.3);''' if 'levels' in o['extras'] else '''    endGame('You cleared every brick!');
    return;''')
    js = f'''const BRICK_ROWS = {rows};
const BRICK_COLS = {cols};
const BRICK_H = 20;
const GAP = 6;
const TOP = 60;
const PADDLE_SPEED = 460;
const BALL_SPEED = {ball};
const ROW_COLORS = [C.accent, C.accent2, C.danger, C.fg];
let paddle = {{ x: 0, y: 0, w: {o['paddle']}, h: 12 }};
let ball = {{ x: 0, y: 0, r: 7, vx: 0, vy: 0 }};
let bricks = [];
let launched = false;{chr(10) + 'let pointerX = null;' if 'mouse' in o['extras'] else ''}

function buildBricks() {{
  bricks = [];
  const width = (W - GAP * (BRICK_COLS + 1)) / BRICK_COLS;
  for (let row = 0; row < BRICK_ROWS; row++) {{
    for (let col = 0; col < BRICK_COLS; col++) {{
      bricks.push({{ x: GAP + col * (width + GAP), y: TOP + row * (BRICK_H + GAP), w: width, h: BRICK_H, row }});
    }}
  }}
}}

function resetBall() {{
  launched = false;
  ball = {{ x: paddle.x + paddle.w / 2, y: paddle.y - 8, r: 7, vx: 0, vy: 0 }};
}}

function reset() {{
  paddle = {{ x: W / 2 - {o['paddle']} / 2, y: H - 36, w: {o['paddle']}, h: 12 }};
  buildBricks();
  resetBall();
}}

function action() {{
  if (launched) return;
  launched = true;
  const speed = BALL_SPEED * (1 + 0.12 * (level - 1));
  ball.vx = speed * 0.6 * (Math.random() < 0.5 ? -1 : 1);
  ball.vy = -speed * 0.8;
}}

function turn() {{}}

function update(dt) {{
  if (held.left) paddle.x -= PADDLE_SPEED * dt;
  if (held.right) paddle.x += PADDLE_SPEED * dt;
{mouse}  paddle.x = clamp(paddle.x, 0, W - paddle.w);
  if (!launched) {{
    ball.x = paddle.x + paddle.w / 2;
    ball.y = paddle.y - ball.r - 1;
    return;
  }}
  ball.x += ball.vx * dt;
  ball.y += ball.vy * dt;
  if (ball.x - ball.r < 0) {{
    ball.x = ball.r;
    ball.vx = Math.abs(ball.vx);
  }}
  if (ball.x + ball.r > W) {{
    ball.x = W - ball.r;
    ball.vx = -Math.abs(ball.vx);
  }}
  if (ball.y - ball.r < 0) {{
    ball.y = ball.r;
    ball.vy = Math.abs(ball.vy);
  }}

  // paddle: where the ball lands sets the new angle
  if (ball.vy > 0 && ball.y + ball.r >= paddle.y && ball.y + ball.r <= paddle.y + paddle.h + 12 &&
      ball.x >= paddle.x - ball.r && ball.x <= paddle.x + paddle.w + ball.r) {{
    const offset = clamp((ball.x - (paddle.x + paddle.w / 2)) / (paddle.w / 2), -1, 1);
    const speed = Math.hypot(ball.vx, ball.vy);
    ball.vx = speed * offset * 0.8;
    ball.vy = -Math.sqrt(speed * speed - ball.vx * ball.vx);
    ball.y = paddle.y - ball.r;
    beep(440, 0.05);
  }}

  for (let i = 0; i < bricks.length; i++) {{
    const brick = bricks[i];
    if (ball.x + ball.r > brick.x && ball.x - ball.r < brick.x + brick.w &&
        ball.y + ball.r > brick.y && ball.y - ball.r < brick.y + brick.h) {{
      bricks.splice(i, 1);
      const overlapX = Math.min(ball.x + ball.r - brick.x, brick.x + brick.w - (ball.x - ball.r));
      const overlapY = Math.min(ball.y + ball.r - brick.y, brick.y + brick.h - (ball.y - ball.r));
      if (overlapX < overlapY) ball.vx = -ball.vx;
      else ball.vy = -ball.vy;
      addScore(10 * (BRICK_ROWS - brick.row));
      beep(700, 0.05);
      break;
    }}
  }}
  if (bricks.length === 0) {{
{cleared}
  }}

  if (ball.y - ball.r > H) {{
    lives -= 1;
    updateHud();
    beep(200, 0.3);
    if (lives <= 0) {{
      endGame('You ran out of balls');
      return;
    }}
    resetBall();
  }}
}}

function drawGame() {{
  bricks.forEach((brick) => {{
    ctx.fillStyle = ROW_COLORS[brick.row % ROW_COLORS.length];
    ctx.fillRect(brick.x, brick.y, brick.w, brick.h);
  }});
  ctx.fillStyle = C.accent;
  ctx.fillRect(paddle.x, paddle.y, paddle.w, paddle.h);
  ctx.fillStyle = C.fg;
  ctx.beginPath();
  ctx.arc(ball.x, ball.y, ball.r, 0, Math.PI * 2);
  ctx.fill();
  if (state === 'playing' && !launched) {{
    ctx.textAlign = 'center';
    ctx.font = '16px system-ui, sans-serif';
    ctx.fillText('Press Space or click to launch', W / 2, H / 2 + 60);
    ctx.textAlign = 'left';
  }}
}}

{hud_text(o)}'''
    return js, 'Bounce the ball and break all the bricks'


def hopper(o):
    speed = {'slow': 140, 'normal': 180, 'fast': 230}[o['speed']]
    faster = '''
    if (score % 5 === 0) {
      level += 1;
      pipeSpeed += 15;
    }''' if 'levels' in o['extras'] else ''
    js = f'''const GRAVITY = 1100;
const FLAP = -340;
const PIPE_W = 64;
const GAP = {o['gap']};
const PIPE_EVERY = 1.5; // seconds between pipes
const START_SPEED = {speed};
let bird = {{ x: 0, y: 0, r: 14, vy: 0 }};
let pipes = [];
let spawnTimer = 0;
let pipeSpeed = START_SPEED;

function reset() {{
  bird = {{ x: W * 0.28, y: H / 2, r: 14, vy: 0 }};
  pipes = [];
  spawnTimer = 0.6;
  pipeSpeed = START_SPEED;
}}

function action() {{
  bird.vy = FLAP;
  beep(600, 0.05);
}}

function turn(name) {{
  if (name === 'up') action();
}}

function update(dt) {{
  bird.vy += GRAVITY * dt;
  bird.y += bird.vy * dt;

  spawnTimer -= dt;
  if (spawnTimer <= 0) {{
    spawnTimer = PIPE_EVERY;
    const top = rand(50, H - GAP - 50);
    pipes.push({{ x: W, top, passed: false }});
  }}

  for (const pipe of pipes) {{
    pipe.x -= pipeSpeed * dt;
    if (!pipe.passed && pipe.x + PIPE_W < bird.x - bird.r) {{
      pipe.passed = true;
      addScore(1);{faster}
    }}
    const insideX = bird.x + bird.r > pipe.x && bird.x - bird.r < pipe.x + PIPE_W;
    const outsideGap = bird.y - bird.r < pipe.top || bird.y + bird.r > pipe.top + GAP;
    if (insideX && outsideGap) {{
      endGame('You hit a pipe');
      return;
    }}
  }}
  pipes = pipes.filter((pipe) => pipe.x + PIPE_W > 0);

  if (bird.y + bird.r > H || bird.y - bird.r < 0) {{
    endGame(bird.y > H / 2 ? 'You fell to the ground' : 'You flew off the top');
  }}
}}

function drawGame() {{
  ctx.fillStyle = C.accent;
  pipes.forEach((pipe) => {{
    ctx.fillRect(pipe.x, 0, PIPE_W, pipe.top);
    ctx.fillRect(pipe.x, pipe.top + GAP, PIPE_W, H - pipe.top - GAP);
  }});
  ctx.fillStyle = C.accent2;
  ctx.beginPath();
  ctx.arc(bird.x, bird.y, bird.r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = C.bg;
  ctx.beginPath();
  ctx.arc(bird.x + 5, bird.y - 4, 3, 0, Math.PI * 2);
  ctx.fill();
}}

{hud_text(o)}'''
    return js, 'Flap through the gaps between the pipes'


def shooter(o):
    enemy = {'slow': 60, 'normal': 85, 'fast': 115}[o['speed']]
    js = f'''const SHIP_SPEED = 360;
const BULLET_SPEED = 520;
const FIRE_DELAY = {o['fire']}; // seconds between shots
const ENEMY_SPEED = {enemy};
const SPAWN_EVERY = 1.1;
let ship = {{ x: 0, y: 0, w: 34, h: 22 }};
let bullets = [];
let enemies = [];
let spawnTimer = 0;
let cooldown = 0;
let enemySpeed = ENEMY_SPEED;

function reset() {{
  ship = {{ x: W / 2 - 17, y: H - 44, w: 34, h: 22 }};
  bullets = [];
  enemies = [];
  spawnTimer = 0.5;
  cooldown = 0;
  enemySpeed = ENEMY_SPEED;
}}

function action() {{
  if (cooldown > 0) return;
  bullets.push({{ x: ship.x + ship.w / 2 - 2, y: ship.y - 10, w: 4, h: 12 }});
  cooldown = FIRE_DELAY;
  beep(900, 0.04);
}}

function turn() {{}}

function update(dt) {{
  if (held.left) ship.x -= SHIP_SPEED * dt;
  if (held.right) ship.x += SHIP_SPEED * dt;
  ship.x = clamp(ship.x, 0, W - ship.w);
  cooldown -= dt;

  bullets.forEach((bullet) => {{ bullet.y -= BULLET_SPEED * dt; }});
  bullets = bullets.filter((bullet) => bullet.y + bullet.h > 0);

  spawnTimer -= dt;
  if (spawnTimer <= 0) {{
    spawnTimer = Math.max(0.35, SPAWN_EVERY - score * 0.004);
    enemies.push({{ x: rand(0, W - 30), y: -24, w: 30, h: 22 }});
  }}
  enemySpeed += dt * 1.5; // a little faster all the time
  enemies.forEach((enemy) => {{ enemy.y += enemySpeed * dt; }});

  for (const enemy of enemies) {{
    for (const bullet of bullets) {{
      if (!bullet.dead && hit(enemy, bullet)) {{
        enemy.dead = true;
        bullet.dead = true;
        addScore(10);
        beep(300, 0.08);
        break;
      }}
    }}
    if (!enemy.dead && (hit(enemy, ship) || enemy.y > H)) {{
      enemy.dead = true;
      lives -= 1;
      updateHud();
      beep(150, 0.3);
      if (lives <= 0) {{
        endGame('Your ship was destroyed');
        return;
      }}
    }}
  }}
  enemies = enemies.filter((enemy) => !enemy.dead);
  bullets = bullets.filter((bullet) => !bullet.dead);
}}

function drawGame() {{
  ctx.fillStyle = C.accent;
  ctx.beginPath();
  ctx.moveTo(ship.x + ship.w / 2, ship.y);
  ctx.lineTo(ship.x + ship.w, ship.y + ship.h);
  ctx.lineTo(ship.x, ship.y + ship.h);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = C.accent2;
  bullets.forEach((bullet) => ctx.fillRect(bullet.x, bullet.y, bullet.w, bullet.h));
  ctx.fillStyle = C.danger;
  enemies.forEach((enemy) => {{
    ctx.fillRect(enemy.x, enemy.y, enemy.w, enemy.h - 6);
    ctx.fillRect(enemy.x + 4, enemy.y + enemy.h - 6, 6, 6);
    ctx.fillRect(enemy.x + enemy.w - 10, enemy.y + enemy.h - 6, 6, 6);
  }});
}}

{hud_text(o)}'''
    return js, 'Move the ship and shoot the enemies before they reach you'


def dodge(o):
    fall = {'slow': 150, 'normal': 200, 'fast': 260}[o['speed']]
    js = f'''const PLAYER_SPEED = 380;
const FALL_SPEED = {fall};
const SPAWN_EVERY = 0.7;
let player = {{ x: 0, y: 0, w: 30, h: 30 }};
let blocks = [];
let spawnTimer = 0;
let survived = 0;
let elapsed = 0;

function reset() {{
  player = {{ x: W / 2 - 15, y: H - 46, w: 30, h: 30 }};
  blocks = [];
  spawnTimer = 0;
  survived = 0;
  elapsed = 0;
}}

function turn() {{}}

function action() {{}}

function update(dt) {{
  if (held.left) player.x -= PLAYER_SPEED * dt;
  if (held.right) player.x += PLAYER_SPEED * dt;
  player.x = clamp(player.x, 0, W - player.w);

  elapsed += dt;
  survived += dt;
  while (survived >= 1) {{
    survived -= 1;
    addScore(1); // one point for every second you last
  }}

  spawnTimer -= dt;
  if (spawnTimer <= 0) {{
    spawnTimer = Math.max(0.18, SPAWN_EVERY - elapsed * 0.01);
    const size = rand(20, 48);
    blocks.push({{ x: rand(0, W - size), y: -size, w: size, h: size, vy: rand(0.75, 1.3) * (FALL_SPEED + elapsed * 4) }});
  }}
  for (const block of blocks) {{
    block.y += block.vy * dt;
    if (hit(block, player)) {{
      endGame('A block hit you after ' + score + ' seconds');
      return;
    }}
  }}
  blocks = blocks.filter((block) => block.y < H);
}}

function drawGame() {{
  ctx.fillStyle = C.danger;
  blocks.forEach((block) => ctx.fillRect(block.x, block.y, block.w, block.h));
  ctx.fillStyle = C.accent;
  ctx.fillRect(player.x, player.y, player.w, player.h);
}}

{hud_text(o)}'''
    return js, 'Dodge the falling blocks for as long as you can'


def catch(o):
    fall = {'slow': 130, 'normal': 170, 'fast': 220}[o['speed']]
    mouse = '''  if (pointerX !== null) basket.x = pointerX - basket.w / 2;
''' if 'mouse' in o['extras'] else ''
    js = f'''const BASKET_SPEED = 420;
const FALL_SPEED = {fall};
const BOMB_CHANCE = {o['bombs']};
let basket = {{ x: 0, y: 0, w: 84, h: 18 }};
let items = [];
let spawnTimer = 0;{chr(10) + 'let pointerX = null;' if 'mouse' in o['extras'] else ''}

function reset() {{
  basket = {{ x: W / 2 - 42, y: H - 34, w: 84, h: 18 }};
  items = [];
  spawnTimer = 0;
}}

function turn() {{}}

function action() {{}}

function loseLife() {{
  lives -= 1;
  updateHud();
  beep(180, 0.25);
  if (lives <= 0) endGame('You ran out of lives');
}}

function update(dt) {{
  if (held.left) basket.x -= BASKET_SPEED * dt;
  if (held.right) basket.x += BASKET_SPEED * dt;
{mouse}  basket.x = clamp(basket.x, 0, W - basket.w);

  spawnTimer -= dt;
  if (spawnTimer <= 0) {{
    spawnTimer = Math.max(0.3, 0.9 - score * 0.01);
    const bomb = Math.random() < BOMB_CHANCE;
    items.push({{ x: rand(12, W - 12), y: -12, r: 11, vy: FALL_SPEED + score * 2, bomb }});
  }}
  for (const item of items) {{
    item.y += item.vy * dt;
    const caught = item.y + item.r >= basket.y && item.y - item.r <= basket.y + basket.h &&
      item.x >= basket.x && item.x <= basket.x + basket.w;
    if (caught) {{
      item.done = true;
      if (item.bomb) {{
        loseLife();
      }} else {{
        addScore(1);
        beep(720, 0.05);
      }}
    }} else if (item.y - item.r > H) {{
      item.done = true;
      if (!item.bomb) loseLife(); // a missed fruit costs a life
    }}
    if (state !== 'playing') return;
  }}
  items = items.filter((item) => !item.done);
}}

function drawGame() {{
  items.forEach((item) => {{
    ctx.fillStyle = item.bomb ? C.danger : C.accent2;
    ctx.beginPath();
    ctx.arc(item.x, item.y, item.r, 0, Math.PI * 2);
    ctx.fill();
    if (item.bomb) {{
      ctx.fillStyle = C.fg;
      ctx.fillRect(item.x - 1, item.y - item.r - 5, 2, 6);
    }}
  }});
  ctx.fillStyle = C.accent;
  ctx.fillRect(basket.x, basket.y, basket.w, basket.h);
  ctx.fillRect(basket.x, basket.y - 10, 6, 10);
  ctx.fillRect(basket.x + basket.w - 6, basket.y - 10, 6, 10);
}}

{hud_text(o)}'''
    return js, 'Catch the fruit with the basket and avoid the bombs'


def platform(o):
    step = 62
    cleared = ('''    level += 1;
    addScore(50);
    beep(990, 0.3);
    buildLevel();
    placePlayer();''' if 'levels' in o['extras'] else '''    addScore(50);
    endGame('You reached the flag!');
    return;''')
    js = f'''const GRAVITY = 1500;
const JUMP = -580;
const RUN = 230;
const STEP = {step}; // height between platforms
let player = {{ x: 0, y: 0, w: 22, h: 28, vx: 0, vy: 0, onGround: false }};
let platforms = [];
let coins = [];
let flag = {{ x: 0, y: 0, w: 16, h: 40 }};

function buildLevel() {{
  platforms = [{{ x: 0, y: H - 20, w: W, h: 20 }}];
  coins = [];
  let x = 40;
  const count = Math.floor((H - 100) / STEP);
  for (let i = 1; i <= count; i++) {{
    const w = rand(80, 120) - level * 4;
    x = clamp(x + rand(-170, 170), 0, W - w);
    const platform = {{ x, y: H - 20 - i * STEP, w, h: 12 }};
    platforms.push(platform);
    coins.push({{ x: platform.x + platform.w / 2 - 7, y: platform.y - 30, w: 14, h: 14 }});
  }}
  const top = platforms[platforms.length - 1];
  flag = {{ x: top.x + top.w - 20, y: top.y - 40, w: 16, h: 40 }};
}}

function placePlayer() {{
  player = {{ x: 20, y: H - 48, w: 22, h: 28, vx: 0, vy: 0, onGround: false }};
}}

function reset() {{
  buildLevel();
  placePlayer();
}}

function action() {{
  if (player.onGround) {{
    player.vy = JUMP;
    player.onGround = false;
    beep(500, 0.06);
  }}
}}

function turn(name) {{
  if (name === 'up') action();
}}

function update(dt) {{
  player.vx = ((held.right ? 1 : 0) - (held.left ? 1 : 0)) * RUN;
  player.vy += GRAVITY * dt;
  const oldBottom = player.y + player.h;
  player.x = clamp(player.x + player.vx * dt, 0, W - player.w);
  player.y += player.vy * dt;
  player.onGround = false;

  // land on a platform only when falling onto its top
  for (const platform of platforms) {{
    const over = player.x + player.w > platform.x && player.x < platform.x + platform.w;
    if (over && player.vy >= 0 && oldBottom <= platform.y && player.y + player.h >= platform.y) {{
      player.y = platform.y - player.h;
      player.vy = 0;
      player.onGround = true;
    }}
  }}

  coins = coins.filter((coin) => {{
    if (!hit(player, coin)) return true;
    addScore(10);
    beep(880, 0.06);
    return false;
  }});

  if (hit(player, flag)) {{
{cleared}
  }}

  if (player.y > H) {{
    lives -= 1;
    updateHud();
    if (lives <= 0) {{
      endGame('You fell too many times');
      return;
    }}
    placePlayer();
  }}
}}

function drawGame() {{
  ctx.fillStyle = C.fg;
  ctx.globalAlpha = 0.55;
  platforms.forEach((platform) => ctx.fillRect(platform.x, platform.y, platform.w, platform.h));
  ctx.globalAlpha = 1;
  ctx.fillStyle = C.accent2;
  coins.forEach((coin) => {{
    ctx.beginPath();
    ctx.arc(coin.x + coin.w / 2, coin.y + coin.h / 2, coin.w / 2, 0, Math.PI * 2);
    ctx.fill();
  }});
  ctx.fillStyle = C.fg;
  ctx.fillRect(flag.x, flag.y, 3, flag.h);
  ctx.fillStyle = C.danger;
  ctx.fillRect(flag.x + 3, flag.y, 16, 11);
  ctx.fillStyle = C.accent;
  ctx.fillRect(player.x, player.y, player.w, player.h);
}}

{hud_text(o)}'''
    return js, 'Jump across the platforms, grab the coins and reach the flag'


GAMES = {'snake': snake, 'paddle': paddle, 'bricks': bricks, 'hopper': hopper, 'shooter': shooter, 'dodge': dodge,
         'catch': catch, 'platform': platform}


# ------------------------------------------------------------------------------------------------- page + request
def page(o):
    game_js, how_to = GAMES[o['kind']](o)
    W, H = o['size']
    c = o['colors']
    stats = ['<span>Score: <b id="score">0</b></span>']
    if KINDS[o['kind']]['lives']:
        stats.append('<span>Lives: <b id="lives">0</b></span>')
    if 'best' in o['extras']:
        stats.append('<span>Best: <b id="best">0</b></span>')
    touch = ''
    if 'touch' in o['extras']:
        names = {'left': '&#9664;', 'right': '&#9654;', 'up': '&#9650;', 'down': '&#9660;'}
        buttons = ''.join(f'\n    <button data-hold="{d}" aria-label="{d}">{names[d]}</button>' for d in KINDS[o['kind']]['moves'])
        touch = f'\n  <div class="touch">{buttons}\n    <button id="action-button">Start / Action</button>\n  </div>'
    help_line = o['help']
    css = f'''* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  background: {c['dim']};
  color: {c['fg']};
  font-family: system-ui, sans-serif;
}}
h1 {{ margin: 0; font-size: 1.6rem; }}
canvas {{
  max-width: 100%;
  height: auto;
  background: {c['bg']};
  border: 3px solid {c['accent']};
  border-radius: 8px;
  touch-action: none;
}}
.stats {{ display: flex; gap: 20px; font-size: 1.05rem; }}
.help {{ margin: 0; opacity: 0.8; font-size: 0.95rem; }}'''
    if touch:
        css += f'''
.touch {{ display: flex; gap: 10px; flex-wrap: wrap; justify-content: center; }}
.touch button {{
  min-width: 64px;
  padding: 14px 18px;
  font-size: 1.2rem;
  border: 0;
  border-radius: 10px;
  background: {c['accent']};
  color: {c['bg']};
  touch-action: none;
}}'''
    script = '\n\n'.join([shell_top(o), shell_helpers(o), game_js, shell_input(o), shell_draw(o, how_to)])
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{o['title']}</title>
<style>
{css}
</style>
</head>
<body>
  <h1>{o['title']}</h1>
  <div class="stats">{''.join(stats)}</div>
  <canvas id="game" width="{W}" height="{H}"></canvas>{touch}
  <p class="help">{help_line}</p>
<script>
{script}
</script>
</body>
</html>'''


def controls_help(o):
    words = {'arrows': {'left': '&larr;', 'right': '&rarr;', 'up': '&uarr;', 'down': '&darr;'},
             'wasd': {'left': 'A', 'right': 'D', 'up': 'W', 'down': 'S'},
             'both': {'left': '&larr; / A', 'right': '&rarr; / D', 'up': '&uarr; / W', 'down': '&darr; / S'}}[o['controls']]
    kind = o['kind']
    moves = KINDS[kind]['moves']
    if kind == 'hopper':
        main = f"Space, {words['up']} or click to flap"
    elif kind == 'platform':
        main = f"{words['left']} {words['right']} to run, Space or {words['up']} to jump"
    else:
        main = ' '.join(words[d] for d in moves) + ' to move'
        if kind == 'shooter':
            main += ', Space or click to shoot'
        if kind == 'bricks':
            main += ', Space or click to launch'
        if 'mouse' in o['extras']:
            main += ' (or use the mouse)'
    return main + '. P pauses, R restarts.'


def reply_text(o, html):
    kind = o['kind']
    keys = {'arrows': 'the arrow keys', 'wasd': 'W, A, S and D', 'both': 'the arrow keys or WASD'}[o['controls']]
    intro = rng_choice(o, [f"Here's {o['title']}, a complete game in one HTML file. Open it in a browser to play.",
                           f"This is {o['title']}: everything (canvas, CSS and JavaScript) is in this one file.",
                           f"Here is {o['title']}, a {o['kind_word']} you can play right away in the browser."])
    if o.get('famous'):
        intro = (f"Here's {o['title']}, an original {o['kind_word']} in that style, all in one HTML file.")
    notes = {
        'snake': f"Steer with {keys}; each piece of food adds a point and makes the snake longer." +
                 (' The snake wraps around the edges.' if 'wrap' in o['extras'] else ' Hitting a wall or yourself ends the game.'),
        'paddle': f"Move your paddle with {keys}. The computer paddle chases the ball; the first to {o.get('win')} points wins.",
        'bricks': f"Move the paddle with {keys}" + (' or the mouse' if 'mouse' in o['extras'] else '') +
                  f", press Space to launch. You have {o['lives']} lives.",
        'hopper': "Press Space, the up key or click to flap. Each pipe you pass is a point.",
        'shooter': f"Move with {keys} and shoot with Space. An enemy that reaches you or the bottom costs a life ({o['lives']} lives).",
        'dodge': f"Move with {keys}. You score a point for every second you survive, and the blocks keep speeding up.",
        'catch': f"Move the basket with {keys}" + (' or the mouse' if 'mouse' in o['extras'] else '') +
                 f". Catch fruit for points; a bomb or a missed fruit costs a life ({o['lives']} lives).",
        'platform': f"Run with {keys}, jump with Space or up. Coins are 10 points and the flag ends the level ({o['lives']} lives).",
    }[kind]
    extras = []
    if 'best' in o['extras']:
        extras.append('your best score is saved in the browser')
    if 'touch' in o['extras']:
        extras.append('on-screen buttons work on phones')
    if 'sound' in o['extras']:
        extras.append('short beeps play for hits and points')
    if 'levels' in o['extras']:
        extras.append('it gets faster as you go' if kind in ('snake', 'hopper') else 'each cleared level starts a harder one')
    tail = ' P pauses and R restarts.' + (' Also: ' + '; '.join(extras) + '.' if extras else '')
    return f"{intro}\n\n```html\n{html}\n```\n\n{notes}{tail}"


def rng_choice(o, options):
    return options[o['pick'] % len(options)]


def options(rng, kind):
    k = KINDS[kind]
    theme = rng.choice(list(THEMES))
    o = {'kind': kind, 'title': rng.choice(k['titles']), 'theme': theme, 'colors': THEMES[theme],
         'size': rng.choice(k['sizes']), 'controls': rng.choices(['arrows', 'wasd', 'both'], [5, 3, 3])[0],
         'speed': rng.choices(['slow', 'normal', 'fast'], [2, 5, 2])[0], 'lives': rng.choice([3, 3, 3, 5, 1]),
         'pick': rng.randrange(1000), 'extras': set()}
    for extra, chance in (('best', 0.35), ('touch', 0.25), ('sound', 0.3), ('levels', 0.3)):
        if rng.random() < chance:
            o['extras'].add(extra)
    if kind == 'snake' and rng.random() < 0.3:
        o['extras'].add('wrap')
    if kind in ('bricks', 'catch') and rng.random() < 0.35:
        o['extras'].add('mouse')
    if kind == 'paddle':
        o['difficulty'] = rng.choice(['easy', 'normal', 'normal', 'hard'])
        o['win'] = rng.choice([5, 7, 10, 11])
        o['extras'].discard('levels')
    if kind == 'bricks':
        o['rows'], o['cols'], o['paddle'] = rng.choice([4, 5, 6]), rng.choice([7, 8, 10]), rng.choice([80, 96, 110])
    if kind == 'hopper':
        o['gap'] = rng.choice([140, 150, 160, 170])
    if kind == 'shooter':
        o['fire'] = rng.choice([0.2, 0.25, 0.3])
    if kind == 'catch':
        o['bombs'] = rng.choice([0.15, 0.2, 0.25])
    if kind in ('dodge',):
        o['extras'].discard('levels')
    o['slug'] = re.sub(r'[^a-z0-9]+', '-', o['title'].lower()).strip('-')
    o['kind_word'] = {'snake': 'snake game', 'paddle': 'paddle game', 'bricks': 'brick breaker', 'hopper': 'flying game',
                      'shooter': 'space shooter', 'dodge': 'dodging game', 'catch': 'catching game',
                      'platform': 'platformer'}[kind]
    return o


def request(rng, o):
    k = KINDS[o['kind']]
    name = rng.choice(k['names'])
    o['famous'] = bool(re.search(r'pong|breakout|arkanoid|flappy|invaders|mario', name))
    bits = []
    if rng.random() < 0.85:
        bits.append(f"use {rng.choice(CONTROL_WORDS[o['controls']])}" if o['kind'] != 'hopper' else
                    rng.choice(['space to flap', 'press space or click to flap', 'tap or space makes it jump']))
    if rng.random() < 0.4:
        word = rng.choice(THEME_WORDS[o['theme']])
        bits.append(word if re.search(r'colors|look|theme|white', word) else word + ' colors')
    if rng.random() < 0.3:
        bits.append(f"call it {o['title']}")
    if k['lives'] and rng.random() < 0.5:
        bits.append(f"{o['lives']} {'life' if o['lives'] == 1 else 'lives'}")
    if o['kind'] == 'paddle' and rng.random() < 0.6:
        bits.append(f"first to {o['win']} wins")
    if o['speed'] != 'normal' and rng.random() < 0.6:
        bits.append({'slow': rng.choice(['make it slow and easy', 'not too fast']),
                     'fast': rng.choice(['make it fast', 'fast and hard'])}[o['speed']])
    words = {'best': ['save the high score', 'keep a best score', 'remember my high score'],
             'touch': ['add buttons for phones', 'make it work on mobile with touch buttons', 'on-screen controls for touch'],
             'sound': ['add sound effects', 'with beep sounds', 'play a sound when I score'],
             'levels': ['it should get harder over time', 'add levels', 'speed up as I score'],
             'wrap': ['the snake goes through the walls', 'wrap around the edges'],
             'mouse': ['mouse control too', 'let me move it with the mouse']}
    for extra in sorted(o['extras']):
        bits.append(rng.choice(words[extra]))
    rng.shuffle(bits)
    opener = rng.choice(['Make', 'Build', 'Create', 'Write', 'Code', 'Can you make', 'I want', 'make me', 'build me',
                         'Please write', 'Could you code', 'i need'])
    where = rng.choice(['', ' in one HTML file', ' with HTML canvas and JavaScript', ' that runs in the browser',
                        ' as a single html page', ' using canvas'])
    text = f"{opener} {name}{where}"
    if bits:
        text += rng.choice([': ', '. ', ', ']) + ', '.join(bits)
    text = text.strip()
    if rng.random() < 0.5:
        text += rng.choice(['.', '!', '', ' please', ' thanks'])
    return text[0].upper() + text[1:] if rng.random() < 0.7 else text.lower()


def build(count, seed=2811):
    rng = random.Random(seed)
    held = held_requests()
    held_sets = [set(h.split()) for h in held]
    rows, seen = [], set()
    kinds = list(KINDS)
    while len(rows) < count:
        kind = kinds[len(rows) % len(kinds)]
        o = options(rng, kind)
        text = request(rng, o)
        n = normal(text)
        if n in held or n in seen or any(len(set(n.split()) ^ h) <= 2 for h in held_sets):
            continue
        seen.add(n)
        o['help'] = controls_help(o)
        html = page(o)
        rows.append({'family': 'games', 'source': 'make_games', 'kind': kind, 'options': {k: (sorted(v) if isinstance(v, set) else v)
                     for k, v in o.items() if k not in ('colors',)}, 'language': 'html',
                     'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': reply_text(o, html)}]})
    for i, r in enumerate(rows):
        r['split'] = 'validation' if i % 25 == 0 else 'train'
    return rows


# ------------------------------------------------------------------------------------------------- checks of ours
def node_check(rows):
    bad = 0
    with tempfile.TemporaryDirectory() as folder:
        for i, r in enumerate(rows):
            html = re.search(r'```html\n(.*?)\n```', r['messages'][1]['content'], re.S).group(1)
            script = re.search(r'<script>\n(.*?)\n</script>', html, re.S).group(1)
            path = Path(folder) / f'{i}.js'
            path.write_text(script)
            if subprocess.run(['node', '--check', str(path)], capture_output=True).returncode:
                bad += 1
                print('node --check fails:', r['kind'], r['options']['title'])
    return bad


SHIM = '<script>window.requestAnimationFrame = (callback) => setTimeout(() => callback(performance.now()), 16);</script>'
PROBE = '''<script>
window.__errors = [];
window.addEventListener('error', (event) => window.__errors.push(String(event.message)));
</script>'''
DRIVE = '''<script>
(function () {
  const keys = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'a', 'd', 'w', 's', ' '];
  const press = (key, type) => document.dispatchEvent(new KeyboardEvent(type, { key, bubbles: true }));
  const seen = new Set();
  setTimeout(() => { press(' ', 'keydown'); press(' ', 'keyup'); }, 200);
  let t = 400;
  for (let i = 0; i < 60; i++) {
    const key = keys[i % keys.length];
    setTimeout(() => { press(key, 'keydown'); seen.add(state); }, t);
    setTimeout(() => press(key, 'keyup'), t + 60);
    t += 90;
  }
  setTimeout(() => { if (state === 'over') { press('r', 'keydown'); seen.add('restarted'); } }, t + 50);
  setTimeout(() => {
    seen.add(state);
    const out = document.createElement('pre');
    out.id = '__result';
    out.textContent = 'RESULT ' + JSON.stringify({ errors: window.__errors, states: [...seen], score });
    document.body.appendChild(out);
  }, t + 400);
})();
</script>'''


def browser_check(rows, per_kind):
    picked, counts = [], {}
    for r in rows:
        if counts.get(r['kind'], 0) < per_kind:
            counts[r['kind']] = counts.get(r['kind'], 0) + 1
            picked.append(r)
    failures = 0
    with tempfile.TemporaryDirectory() as folder:
        for i, r in enumerate(picked):
            html = re.search(r'```html\n(.*?)\n```', r['messages'][1]['content'], re.S).group(1)
            html = html.replace('<head>', '<head>\n' + PROBE + SHIM, 1).replace('</body>', DRIVE + '\n</body>', 1)
            path = Path(folder) / f'game-{i}.html'
            path.write_text(html)
            run = subprocess.run([CHROME, '--headless=new', '--no-first-run', f'--user-data-dir={folder}/profile',
                                  '--virtual-time-budget=12000', '--dump-dom', path.as_uri()],
                                 capture_output=True, text=True, timeout=120)
            found = re.search(r'RESULT (\{.*?\})</pre>', run.stdout)
            result = json.loads(found.group(1).replace('&quot;', '"')) if found else None
            ok = bool(result) and not result['errors'] and 'playing' in result['states']
            failures += not ok
            print(('ok  ' if ok else 'FAIL'), r['kind'], r['options']['title'], sorted(r['options']['extras']),
                  r['options']['controls'], result)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--count', type=int, default=2400)
    parser.add_argument('--check', action='store_true', help='also run 6 games of each kind in headless Chrome (offscreen)')
    parser.add_argument('--per-kind', type=int, default=6)
    args = parser.parse_args()
    rows = build(args.count)
    bad = node_check(rows)
    if args.check:
        bad += browser_check(rows, args.per_kind)
    if bad:
        raise SystemExit(f'{bad} games failed their checks; nothing written')
    with OUT.open('w', encoding='utf-8') as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
    kinds = {k: sum(r['kind'] == k for r in rows) for k in KINDS}
    print(f"{len(rows):,} games ({sum(r['split'] == 'validation' for r in rows)} validation) -> {OUT}: {kinds}")


if __name__ == '__main__':
    main()
