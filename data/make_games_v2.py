"""games-v2: six more kinds of canvas game in one HTML file, for Cide on Qwen v3.1 (2026-11-29).

Cide-Qwen v3 learned data/make_games.py's eight kinds (games 14/24), but asked for a kind it never saw it mostly wrote one
of those eight (new kinds 1/8). This adds six more kinds with different mechanics, so the model sees more ways a game
can be put together: tower stacker (timing, one button), memory cards (mouse grid + keyboard cursor), maze escape
(generated maze, grid moves, timer), pattern pads (watch then repeat a sequence), mini golf (aim with the mouse,
friction, bouncing off walls) and a sky climber (bounce up platforms, scrolling camera, wrap around the sides).

None of these is one of kelus.game_eval's "new" kinds (balloon popping, lane racing, whack-a-mole, endless runner, ghost
chase, rotating rock shooter, fishing, turret); those stay unseen so that test still measures games the model was never
shown. Rows whose words match any game_eval request are dropped, as in make_games.py.

Same page shell, themes, extras (best score behind try/catch, touch buttons, beeps, levels) and checks as make_games.py:
node --check on every game, and --check runs a sample in headless Chrome (offscreen) with a timer-driven
requestAnimationFrame. Only these templates of ours are run, never model output.

    python3 -I data/make_games_v2.py            # writes data/games-v2.jsonl (new kinds only)
    python3 -I data/make_games_v2.py --check    # + browser check of 6 games of each kind
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
sys.path.insert(0, str(ROOT))
import make_games as G  # noqa: E402
from make_games import CONTROL_WORDS, THEME_WORDS, THEMES, hud_text  # noqa: E402
from kelus.game_eval import normal, requests as held_requests  # noqa: E402

OUT = ROOT / 'data' / 'games-v2.jsonl'

NEW_KINDS = {
    'stacker': dict(titles=['Tower Drop', 'Stack Up', 'Sky Stack', 'Block Tower', 'Balance Builder'],
                    names=['a block stacking game', 'a tower stacking game where blocks slide and I drop them',
                           'a stack the blocks game', 'a timing game where I stack sliding blocks into a tower',
                           'a stacking game where the tower gets narrower when I miss'],
                    sizes=[(400, 600), (480, 640), (420, 620)], moves=(), lives=False),
    'memory': dict(titles=['Pair Finder', 'Card Recall', 'Match Up', 'Flip & Find', 'Twin Tiles'],
                   names=['a memory card matching game', 'a game where I flip cards to find pairs',
                          'a concentration style card game', 'a memory game with face down cards', 'a match the pairs game'],
                   sizes=[(480, 520), (600, 520), (640, 560)], moves=('left', 'right', 'up', 'down'), lives=False),
    'maze': dict(titles=['Maze Escape', 'Lost Corridors', 'Labyrinth Run', 'Exit Hunt', 'Grid Maze'],
                 names=['a maze game', 'a random maze I have to escape', 'a maze game with a timer',
                        'a labyrinth game where I find the exit', 'a game that makes a new maze every time'],
                 sizes=[(600, 480), (640, 520), (520, 560)], moves=('left', 'right', 'up', 'down'), lives=False),
    'pads': dict(titles=['Echo Pads', 'Color Recall', 'Glow Sequence', 'Pattern Pads', 'Memory Lights'],
                 names=['a simon says memory game', 'a game where four colored pads light up and I repeat the pattern',
                        'a color sequence memory game', 'a repeat the pattern game with four buttons',
                        'a game like simon with lights and sounds'],
                 sizes=[(480, 520), (520, 560), (600, 600)], moves=('up', 'right', 'down', 'left'), lives=False),
    'golf': dict(titles=['Mini Putt', 'Pocket Golf', 'Putt Park', 'Tiny Greens', 'Hole in One'],
                 names=['a mini golf game', 'a minigolf game with walls', 'a putting game where I aim and shoot a ball into a hole',
                        'a top-down golf game', 'a crazy golf game with obstacles'],
                 sizes=[(640, 420), (720, 440), (600, 400)], moves=('left', 'right', 'up', 'down'), lives=False),
    'climber': dict(titles=['Sky Bounce', 'Cloud Climber', 'Up Up Up', 'Bounce Tower', 'Spring Hop'],
                    names=['a doodle jump style game', 'a vertical jumping game where I bounce up on platforms',
                           'a climbing game that keeps going up', 'a bouncing climber that never ends',
                           'a game where my character bounces from platform to platform going higher'],
                    sizes=[(400, 600), (420, 640), (480, 640)], moves=('left', 'right'), lives=False),
}
KIND_WORD = {'stacker': 'stacking game', 'memory': 'memory card game', 'maze': 'maze game', 'pads': 'pattern memory game',
             'golf': 'mini golf game', 'climber': 'climbing game'}
FAMOUS = r'simon|doodle jump'

POINTER = '''function pointOf(event) {
  const box = canvas.getBoundingClientRect();
  return { x: (event.clientX - box.left) * (W / box.width), y: (event.clientY - box.top) * (H / box.height) };
}'''


# ------------------------------------------------------------------------------------------------------ the games
def stacker(o):
    speed = {'slow': 160, 'normal': 220, 'fast': 300}[o['speed']]
    levels = '\n  level = 1 + Math.floor((stack.length - 1) / 10);' if 'levels' in o['extras'] else ''
    js = f'''const BLOCK_H = {o['block']};
const BASE_W = {o['base']};
const START_SPEED = {speed};
const PERFECT = 6; // a drop this close to the block below keeps the full width
let stack = [];
let moving = null;
let pieces = [];
let cameraY = 0;
let direction = 1;

function reset() {{
  stack = [{{ x: (W - BASE_W) / 2, w: BASE_W }}];
  pieces = [];
  cameraY = 0;
  direction = 1;
  spawn();
}}

function spawn() {{
  const top = stack[stack.length - 1];
  direction = -direction;
  moving = {{ x: direction > 0 ? 0 : W - top.w, w: top.w, speed: START_SPEED + stack.length * {o['ramp']} }};
}}

function rowY(index) {{
  return H - (index + 1) * BLOCK_H + cameraY;
}}

function turn() {{}}

function action() {{
  if (!moving) return;
  const top = stack[stack.length - 1];
  const left = Math.max(moving.x, top.x);
  const right = Math.min(moving.x + moving.w, top.x + top.w);
  const overlap = right - left;
  if (overlap <= 0) {{
    pieces.push({{ x: moving.x, w: moving.w, y: rowY(stack.length), vy: 0 }});
    moving = null;
    endGame('The block missed the tower');
    return;
  }}
  if (Math.abs(moving.x - top.x) <= PERFECT) {{
    stack.push({{ x: top.x, w: top.w }});
    addScore(2);
    beep(990, 0.08);
  }} else {{
    // the part hanging over the edge is cut off and falls
    const cutX = moving.x < top.x ? moving.x : right;
    pieces.push({{ x: cutX, w: moving.w - overlap, y: rowY(stack.length), vy: 0 }});
    stack.push({{ x: left, w: overlap }});
    addScore(1);
    beep(520, 0.05);
  }}{levels}
  spawn();
}}

function update(dt) {{
  if (moving) {{
    moving.x += direction * moving.speed * dt;
    if (moving.x < 0) {{
      moving.x = 0;
      direction = 1;
    }}
    if (moving.x + moving.w > W) {{
      moving.x = W - moving.w;
      direction = -1;
    }}
  }}
  for (const piece of pieces) {{
    piece.vy += 1400 * dt;
    piece.y += piece.vy * dt;
  }}
  pieces = pieces.filter((piece) => piece.y < H + 40);
  // the view slides up as the tower grows
  const target = Math.max(0, (stack.length + 1) * BLOCK_H - H * 0.6);
  cameraY += (target - cameraY) * Math.min(1, dt * 5);
}}

function drawGame() {{
  stack.forEach((block, index) => {{
    ctx.fillStyle = index % 2 ? C.accent : C.accent2;
    ctx.fillRect(block.x, rowY(index), block.w, BLOCK_H - 2);
  }});
  if (moving) {{
    ctx.fillStyle = C.fg;
    ctx.fillRect(moving.x, rowY(stack.length), moving.w, BLOCK_H - 2);
  }}
  ctx.fillStyle = C.danger;
  pieces.forEach((piece) => ctx.fillRect(piece.x, piece.y, piece.w, BLOCK_H - 2));
}}

{hud_text(o, "'Height: ' + (stack.length - 1)")}'''
    return js, 'Press Space or click to drop the sliding block onto the tower'


def memory(o):
    cols, rows = o['grid']
    timer = o['timer'] or 0
    done = ('''      level += 1;
      addScore(Math.ceil(timeLeft) + 20);
      reset();''' if 'levels' in o['extras'] else "      endGame('You found every pair in ' + moves + ' moves');")
    clock = ('''  timeLeft -= dt;
  if (timeLeft <= 0) {
    timeLeft = 0;
    endGame('Time is up: ' + found + ' of ' + PAIRS + ' pairs found');
  }''' if timer else '  timeLeft += dt; // no limit: the clock just counts up')
    js = f'''const COLS = {cols};
const ROWS = {rows};
const PAIRS = COLS * ROWS / 2;
const TIME_LIMIT = {timer}; // seconds, 0 = no limit
const PAD = 10;
const TOP = 44;
const CARD_W = (W - PAD * (COLS + 1)) / COLS;
const CARD_H = (H - TOP - PAD * (ROWS + 1)) / ROWS;
const SHAPES = ['circle', 'square', 'triangle', 'diamond'];
let cards = [];
let first = null;
let second = null;
let waitTimer = 0;
let moves = 0;
let found = 0;
let timeLeft = TIME_LIMIT;
let cursor = 0;

function shuffle(list) {{
  for (let i = list.length - 1; i > 0; i--) {{
    const j = Math.floor(Math.random() * (i + 1));
    [list[i], list[j]] = [list[j], list[i]];
  }}
  return list;
}}

function reset() {{
  const values = [];
  for (let i = 0; i < PAIRS; i++) values.push(i, i);
  cards = shuffle(values).map((value) => ({{ value, open: false, matched: false }}));
  first = null;
  second = null;
  waitTimer = 0;
  moves = 0;
  found = 0;
  timeLeft = TIME_LIMIT;
  cursor = 0;
}}

function cardBox(index) {{
  const col = index % COLS;
  const row = Math.floor(index / COLS);
  return {{ x: PAD + col * (CARD_W + PAD), y: TOP + PAD + row * (CARD_H + PAD), w: CARD_W, h: CARD_H }};
}}

{POINTER}

function flip(index) {{
  const card = cards[index];
  if (waitTimer > 0 || !card || card.open || card.matched) return;
  card.open = true;
  beep(600, 0.04);
  if (first === null) {{
    first = index;
    return;
  }}
  second = index;
  moves += 1;
  if (cards[first].value === card.value) {{
    cards[first].matched = true;
    card.matched = true;
    found += 1;
    addScore(10);
    beep(880, 0.1);
    first = null;
    second = null;
    if (found === PAIRS) {{
{done}
    }}
  }} else {{
    waitTimer = 0.8; // show the two cards, then turn them back
  }}
}}

function turn(direction) {{
  const col = cursor % COLS;
  const row = Math.floor(cursor / COLS);
  if (direction === 'left') cursor = row * COLS + (col + COLS - 1) % COLS;
  if (direction === 'right') cursor = row * COLS + (col + 1) % COLS;
  if (direction === 'up') cursor = ((row + ROWS - 1) % ROWS) * COLS + col;
  if (direction === 'down') cursor = ((row + 1) % ROWS) * COLS + col;
}}

function action(event) {{
  if (!event) {{
    flip(cursor); // Space flips the card under the keyboard cursor
    return;
  }}
  const point = pointOf(event);
  const index = cards.findIndex((card, i) => hit({{ x: point.x, y: point.y, w: 1, h: 1 }}, cardBox(i)));
  if (index >= 0) {{
    cursor = index;
    flip(index);
  }}
}}

function update(dt) {{
  if (waitTimer > 0) {{
    waitTimer -= dt;
    if (waitTimer <= 0) {{
      cards[first].open = false;
      cards[second].open = false;
      first = null;
      second = null;
    }}
  }}
{clock}
}}

function drawSymbol(value, box) {{
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  const r = Math.min(box.w, box.h) * 0.28;
  ctx.fillStyle = 'hsl(' + Math.round(value * 360 / PAIRS) + ', 75%, 50%)';
  const shape = SHAPES[value % SHAPES.length];
  ctx.beginPath();
  if (shape === 'circle') {{
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
  }} else if (shape === 'square') {{
    ctx.rect(cx - r, cy - r, r * 2, r * 2);
  }} else if (shape === 'triangle') {{
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r, cy + r);
    ctx.lineTo(cx - r, cy + r);
    ctx.closePath();
  }} else {{
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r, cy);
    ctx.lineTo(cx, cy + r);
    ctx.lineTo(cx - r, cy);
    ctx.closePath();
  }}
  ctx.fill();
}}

function drawGame() {{
  cards.forEach((card, index) => {{
    const box = cardBox(index);
    ctx.globalAlpha = card.matched ? 0.45 : 1;
    ctx.fillStyle = card.open || card.matched ? C.fg : C.accent;
    ctx.fillRect(box.x, box.y, box.w, box.h);
    if (card.open || card.matched) drawSymbol(card.value, box);
    ctx.globalAlpha = 1;
    if (index === cursor) {{
      ctx.strokeStyle = C.accent2;
      ctx.lineWidth = 3;
      ctx.strokeRect(box.x - 3, box.y - 3, box.w + 6, box.h + 6);
    }}
  }});
}}

{hud_text(o, "'Moves: ' + moves + '   Time: ' + Math.ceil(timeLeft)")}'''
    return js, 'Click two cards (or move with the keys and press Space) to find matching pairs'


def maze(o):
    cols, rows = o['grid']
    escaped = ('''  level += 1;
  reset(); // a new maze, with a little less time''' if 'levels' in o['extras']
               else "  endGame('You escaped with ' + Math.ceil(timeLeft) + ' seconds left');")
    js = f'''const COLS = {cols};
const ROWS = {rows};
const TIME_LIMIT = {o['timer']};
const TOP = 40;
const CELL = Math.floor(Math.min(W / COLS, (H - TOP) / ROWS));
const OX = Math.floor((W - CELL * COLS) / 2);
const OY = TOP + Math.floor((H - TOP - CELL * ROWS) / 2);
const STEP = {{ up: [0, -1], right: [1, 0], down: [0, 1], left: [-1, 0] }};
let cells = [];
let player = {{ col: 0, row: 0 }};
let timeLeft = TIME_LIMIT;
let steps = 0;

function cellAt(col, row) {{
  return cells[row * COLS + col];
}}

// depth-first "recursive backtracker": every cell is reachable and there is exactly one path between two cells
function buildMaze() {{
  cells = [];
  for (let i = 0; i < COLS * ROWS; i++) cells.push({{ up: true, right: true, down: true, left: true, seen: false }});
  const sides = [['up', 0, -1, 'down'], ['right', 1, 0, 'left'], ['down', 0, 1, 'up'], ['left', -1, 0, 'right']];
  const path = [{{ col: 0, row: 0 }}];
  cellAt(0, 0).seen = true;
  while (path.length) {{
    const here = path[path.length - 1];
    const open = sides.filter(([, dx, dy]) => {{
      const col = here.col + dx;
      const row = here.row + dy;
      return col >= 0 && row >= 0 && col < COLS && row < ROWS && !cellAt(col, row).seen;
    }});
    if (!open.length) {{
      path.pop();
      continue;
    }}
    const [side, dx, dy, back] = open[Math.floor(Math.random() * open.length)];
    const next = {{ col: here.col + dx, row: here.row + dy }};
    cellAt(here.col, here.row)[side] = false;
    cellAt(next.col, next.row)[back] = false;
    cellAt(next.col, next.row).seen = true;
    path.push(next);
  }}
}}

function reset() {{
  buildMaze();
  player = {{ col: 0, row: 0 }};
  timeLeft = Math.max(15, TIME_LIMIT - (level - 1) * 5);
  steps = 0;
}}

function escape() {{
  addScore(10 + Math.ceil(timeLeft));
  beep(880, 0.2);
{escaped}
}}

function turn(direction) {{
  if (cellAt(player.col, player.row)[direction]) {{
    beep(120, 0.03); // a wall
    return;
  }}
  player.col += STEP[direction][0];
  player.row += STEP[direction][1];
  steps += 1;
  if (player.col === COLS - 1 && player.row === ROWS - 1) escape();
}}

function action() {{}}

function update(dt) {{
  timeLeft -= dt;
  if (timeLeft <= 0) {{
    timeLeft = 0;
    endGame('Time ran out inside the maze');
  }}
}}

function drawGame() {{
  ctx.fillStyle = C.accent2;
  ctx.fillRect(OX + (COLS - 1) * CELL + 3, OY + (ROWS - 1) * CELL + 3, CELL - 6, CELL - 6);
  ctx.strokeStyle = C.fg;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let row = 0; row < ROWS; row++) {{
    for (let col = 0; col < COLS; col++) {{
      const cell = cellAt(col, row);
      const x = OX + col * CELL;
      const y = OY + row * CELL;
      if (cell.up) {{ ctx.moveTo(x, y); ctx.lineTo(x + CELL, y); }}
      if (cell.right) {{ ctx.moveTo(x + CELL, y); ctx.lineTo(x + CELL, y + CELL); }}
      if (cell.down) {{ ctx.moveTo(x, y + CELL); ctx.lineTo(x + CELL, y + CELL); }}
      if (cell.left) {{ ctx.moveTo(x, y); ctx.lineTo(x, y + CELL); }}
    }}
  }}
  ctx.stroke();
  ctx.fillStyle = C.accent;
  ctx.beginPath();
  ctx.arc(OX + player.col * CELL + CELL / 2, OY + player.row * CELL + CELL / 2, CELL * 0.32, 0, Math.PI * 2);
  ctx.fill();
}}

{hud_text(o, "'Time: ' + Math.ceil(timeLeft)")}'''
    return js, 'Find the way to the glowing exit before the time runs out'


def pads(o):
    show = {'slow': 0.8, 'normal': 0.6, 'fast': 0.45}[o['speed']]
    js = f'''const PADS = [
  {{ name: 'up', color: '#2ecc71', tone: 392 }},
  {{ name: 'right', color: '#e74c3c', tone: 330 }},
  {{ name: 'down', color: '#f1c40f', tone: 262 }},
  {{ name: 'left', color: '#3498db', tone: 523 }},
];
const SHOW_TIME = {show}; // seconds per step while the pattern plays
let sequence = [];
let phase = 'pause'; // pause, show, input
let showIndex = 0;
let inputIndex = 0;
let timer = 0;
let lit = -1;
let litTimer = 0;

function padBox(index) {{
  // a plus shape: up, right, down and left around an empty middle
  const size = (Math.min(W, H - 50) - 40) / 3;
  const cx = W / 2;
  const cy = 50 + (H - 50) / 2;
  const spots = [
    [cx - size / 2, cy - size * 1.5 - 8],
    [cx + size / 2 + 8, cy - size / 2],
    [cx - size / 2, cy + size / 2 + 8],
    [cx - size * 1.5 - 8, cy - size / 2],
  ];
  return {{ x: spots[index][0], y: spots[index][1], w: size, h: size }};
}}

function randomPad() {{
  return Math.floor(Math.random() * PADS.length);
}}

function reset() {{
  sequence = [randomPad()];
  phase = 'pause';
  timer = 0.8;
  showIndex = 0;
  inputIndex = 0;
  lit = -1;
  litTimer = 0;
}}

function light(index, seconds) {{
  lit = index;
  litTimer = seconds;
  beep(PADS[index].tone, seconds);
}}

function press(index) {{
  if (phase !== 'input' || index < 0) return;
  light(index, 0.25);
  if (index !== sequence[inputIndex]) {{
    endGame('Wrong pad: you remembered ' + (sequence.length - 1) + ' steps');
    return;
  }}
  inputIndex += 1;
  if (inputIndex === sequence.length) {{
    addScore(1);
    sequence.push(randomPad()); // one more step each round
    phase = 'pause';
    timer = 1;
  }}
}}

{POINTER}

function turn(direction) {{
  press(PADS.findIndex((pad) => pad.name === direction));
}}

function action(event) {{
  if (!event) return;
  const point = pointOf(event);
  press(PADS.findIndex((pad, i) => hit({{ x: point.x, y: point.y, w: 1, h: 1 }}, padBox(i))));
}}

function update(dt) {{
  if (litTimer > 0) {{
    litTimer -= dt;
    if (litTimer <= 0) lit = -1;
  }}
  const step = Math.max(0.25, SHOW_TIME - sequence.length * 0.02);
  timer -= dt;
  if (phase === 'pause' && timer <= 0) {{
    phase = 'show';
    showIndex = 0;
    timer = 0;
  }} else if (phase === 'show' && timer <= 0) {{
    if (showIndex < sequence.length) {{
      light(sequence[showIndex], step * 0.7);
      showIndex += 1;
      timer = step;
    }} else {{
      phase = 'input';
      inputIndex = 0;
    }}
  }}
}}

function drawGame() {{
  PADS.forEach((pad, index) => {{
    const box = padBox(index);
    ctx.globalAlpha = index === lit ? 1 : 0.3;
    ctx.fillStyle = pad.color;
    ctx.fillRect(box.x, box.y, box.w, box.h);
  }});
  ctx.globalAlpha = 1;
  ctx.fillStyle = C.fg;
  ctx.textAlign = 'center';
  ctx.font = '16px system-ui, sans-serif';
  ctx.fillText(phase === 'input' ? 'Your turn' : 'Watch the pattern', W / 2, 50 + (H - 50) / 2 + 5);
  ctx.textAlign = 'left';
}}

{hud_text(o, "'Round: ' + sequence.length")}'''
    return js, 'Watch the pads light up, then repeat the pattern'


def golf(o):
    js = f'''const HOLES = {o['holes']};
const MAX_POWER = 900;
const BALL_R = 7;
const HOLE_R = 12;
let hole = 1;
let strokes = 0;
let total = 0;
let ball = {{ x: 0, y: 0, vx: 0, vy: 0 }};
let cup = {{ x: 0, y: 0 }};
let walls = [];
let aim = {{ x: 0, y: 0 }};
let angle = 0;
let power = 0.5;
let usingMouse = false;

function around(point, r) {{
  return {{ x: point.x - r, y: point.y - r, w: r * 2, h: r * 2 }};
}}

function buildHole() {{
  ball = {{ x: 60, y: rand(80, H - 60), vx: 0, vy: 0 }};
  cup = {{ x: W - 70, y: rand(70, H - 70) }};
  walls = [];
  const count = 1 + Math.min(4, hole);
  for (let i = 0; i < count; i++) {{
    const vertical = Math.random() < 0.6;
    const w = vertical ? 18 : rand(80, 160);
    const h = vertical ? rand(80, H * 0.45) : 18;
    const wall = {{ x: rand(130, W - 160), y: rand(40, H - h - 20), w, h }};
    if (!hit(wall, around(cup, 30)) && !hit(wall, around(ball, 30))) walls.push(wall);
  }}
  angle = Math.atan2(cup.y - ball.y, cup.x - ball.x);
  strokes = 0;
}}

function reset() {{
  hole = 1;
  total = 0;
  buildHole();
}}

{POINTER}

canvas.addEventListener('pointermove', (event) => {{
  aim = pointOf(event);
  usingMouse = true;
}});

function rolling() {{
  return ball.vx !== 0 || ball.vy !== 0;
}}

function aimAtPointer() {{
  const dx = aim.x - ball.x;
  const dy = aim.y - ball.y;
  angle = Math.atan2(dy, dx);
  power = clamp(Math.hypot(dx, dy) / 250, 0.1, 1); // farther pointer = harder shot
}}

function shoot() {{
  if (rolling()) return;
  ball.vx = Math.cos(angle) * power * MAX_POWER;
  ball.vy = Math.sin(angle) * power * MAX_POWER;
  strokes += 1;
  beep(300, 0.05);
}}

function action(event) {{
  if (event) {{
    aim = pointOf(event);
    usingMouse = true;
    aimAtPointer();
  }}
  shoot();
}}

function turn() {{}}

function moveAxis(axis, amount) {{
  ball[axis] += amount;
  const out = axis === 'x' ? ball.x < BALL_R || ball.x > W - BALL_R : ball.y < BALL_R || ball.y > H - BALL_R;
  if (out || walls.some((wall) => hit(around(ball, BALL_R), wall))) {{
    ball[axis] -= amount; // step back and bounce
    if (axis === 'x') ball.vx = -ball.vx * 0.8;
    else ball.vy = -ball.vy * 0.8;
    beep(200, 0.03);
  }}
}}

function sink() {{
  ball.vx = 0;
  ball.vy = 0;
  total += strokes;
  addScore(Math.max(10, 60 - strokes * 10));
  beep(880, 0.25);
  if (hole >= HOLES) {{
    endGame('Course finished in ' + total + ' strokes');
    return;
  }}
  hole += 1;
  buildHole();
}}

function update(dt) {{
  if (!rolling()) {{
    if (held.left) {{ angle -= 2.5 * dt; usingMouse = false; }}
    if (held.right) {{ angle += 2.5 * dt; usingMouse = false; }}
    if (held.up) {{ power = clamp(power + 0.8 * dt, 0.1, 1); usingMouse = false; }}
    if (held.down) {{ power = clamp(power - 0.8 * dt, 0.1, 1); usingMouse = false; }}
    if (usingMouse) aimAtPointer();
    return;
  }}
  // small steps so a fast ball can't pass through a wall
  const parts = Math.max(1, Math.ceil(Math.hypot(ball.vx, ball.vy) * dt / 4));
  for (let i = 0; i < parts; i++) {{
    moveAxis('x', ball.vx * dt / parts);
    moveAxis('y', ball.vy * dt / parts);
  }}
  const friction = Math.pow(0.4, dt);
  ball.vx *= friction;
  ball.vy *= friction;
  if (Math.hypot(ball.vx, ball.vy) < 12) {{
    ball.vx = 0;
    ball.vy = 0;
  }}
  if (Math.hypot(ball.x - cup.x, ball.y - cup.y) < HOLE_R && Math.hypot(ball.vx, ball.vy) < 450) sink();
}}

function drawGame() {{
  ctx.fillStyle = C.dim;
  ctx.beginPath();
  ctx.arc(cup.x, cup.y, HOLE_R, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = C.fg;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = C.accent2;
  walls.forEach((wall) => ctx.fillRect(wall.x, wall.y, wall.w, wall.h));
  if (!rolling()) {{
    const length = 30 + power * 90;
    ctx.strokeStyle = C.accent;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(ball.x, ball.y);
    ctx.lineTo(ball.x + Math.cos(angle) * length, ball.y + Math.sin(angle) * length);
    ctx.stroke();
    ctx.setLineDash([]);
  }}
  ctx.fillStyle = C.fg;
  ctx.beginPath();
  ctx.arc(ball.x, ball.y, BALL_R, 0, Math.PI * 2);
  ctx.fill();
}}

{hud_text(o, "'Hole: ' + hole + '/' + HOLES + '   Strokes: ' + strokes")}'''
    return js, 'Aim with the mouse or the keys, then click or press Space to putt'


def climber(o):
    mouse = ('''  if (pointerX !== null && move === 0) {
    player.x += clamp(pointerX - (player.x + player.w / 2), -MOVE * dt, MOVE * dt);
  }
''' if 'mouse' in o['extras'] else '')
    levels = '\n  level = 1 + Math.floor(score / 100);' if 'levels' in o['extras'] else ''
    js = f'''const GRAVITY = 1300;
const BOUNCE = -{o['bounce']};
const MOVE = 320;
const GAP = {o['gap']}; // height between platforms
let player = {{ x: 0, y: 0, w: 28, h: 28, vy: 0 }};
let platforms = [];
let cameraY = 0;{chr(10) + 'let pointerX = null;' if 'mouse' in o['extras'] else ''}

function makePlatform(y) {{
  const w = Math.max(40, rand(56, 84) - (level - 1) * 3);
  const movingChance = Math.min(0.4, 0.05 - y / 8000);
  const vx = Math.random() < movingChance ? rand(60, 120) * (Math.random() < 0.5 ? -1 : 1) : 0;
  return {{ x: rand(0, W - w), y, w, h: 12, vx }};
}}

function reset() {{
  player = {{ x: W / 2 - 14, y: H - 80, w: 28, h: 28, vy: BOUNCE }};
  platforms = [{{ x: W / 2 - 40, y: H - 30, w: 80, h: 12, vx: 0 }}];
  cameraY = 0;
  let y = H - 30;
  while (y > -H) {{
    y -= GAP;
    platforms.push(makePlatform(y));
  }}
}}

function turn() {{}}

function action() {{}}

function update(dt) {{
  const move = (held.right ? 1 : 0) - (held.left ? 1 : 0);
  player.x += move * MOVE * dt;
{mouse}  // leaving one side brings you back on the other
  if (player.x + player.w < 0) player.x = W;
  if (player.x > W) player.x = -player.w;

  const oldBottom = player.y + player.h;
  player.vy += GRAVITY * dt;
  player.y += player.vy * dt;
  for (const platform of platforms) {{
    if (platform.vx) {{
      platform.x += platform.vx * dt;
      if (platform.x < 0 || platform.x + platform.w > W) {{
        platform.vx = -platform.vx;
        platform.x = clamp(platform.x, 0, W - platform.w);
      }}
    }}
    const over = player.x + player.w > platform.x && player.x < platform.x + platform.w;
    if (over && player.vy > 0 && oldBottom <= platform.y && player.y + player.h >= platform.y) {{
      player.y = platform.y - player.h;
      player.vy = BOUNCE; // land on a platform from above: bounce up again
      beep(520, 0.04);
    }}
  }}

  // the camera follows the player up, never down
  cameraY = Math.min(cameraY, player.y - H * 0.4);
  const climbed = Math.floor((H - 80 - player.y) / 10);
  if (climbed > score) addScore(climbed - score);{levels}

  platforms = platforms.filter((platform) => platform.y - cameraY < H + 20);
  let top = platforms.length ? Math.min(...platforms.map((platform) => platform.y)) : player.y;
  while (top - cameraY > -60) {{
    top -= GAP + rand(-10, 12);
    platforms.push(makePlatform(top));
  }}
  if (player.y - cameraY > H) endGame('You fell after climbing ' + score + ' meters');
}}

function drawGame() {{
  ctx.save();
  ctx.translate(0, -cameraY);
  platforms.forEach((platform) => {{
    ctx.fillStyle = platform.vx ? C.accent2 : C.fg;
    ctx.fillRect(platform.x, platform.y, platform.w, platform.h);
  }});
  ctx.fillStyle = C.accent;
  ctx.fillRect(player.x, player.y, player.w, player.h);
  ctx.restore();
}}

{hud_text(o)}'''
    return js, 'Steer left and right; you bounce up off every platform you land on'


NEW_GAMES = {'stacker': stacker, 'memory': memory, 'maze': maze, 'pads': pads, 'golf': golf, 'climber': climber}
G.KINDS.update(NEW_KINDS)  # make_games.page and its shell read these
G.GAMES.update(NEW_GAMES)


# ------------------------------------------------------------------------------------------------- page + request
def controls_help(o):
    words = {'arrows': {'left': '&larr;', 'right': '&rarr;', 'up': '&uarr;', 'down': '&darr;'},
             'wasd': {'left': 'A', 'right': 'D', 'up': 'W', 'down': 'S'},
             'both': {'left': '&larr; / A', 'right': '&rarr; / D', 'up': '&uarr; / W', 'down': '&darr; / S'}}[o['controls']]
    kind = o['kind']
    main = {
        'stacker': 'Space or click drops the block',
        'memory': f"Click a card to flip it (or {words['left']} {words['right']} {words['up']} {words['down']} and Space)",
        'maze': ' '.join(words[d] for d in ('left', 'right', 'up', 'down')) + ' to walk the maze',
        'pads': f"Click a pad (or press {words['up']} {words['right']} {words['down']} {words['left']})",
        'golf': f"Aim with the mouse and click to putt ({words['left']} {words['right']} aim, {words['up']} {words['down']} power, Space putts)",
        'climber': f"{words['left']} {words['right']} to steer" + (' (or use the mouse)' if 'mouse' in o['extras'] else ''),
    }[kind]
    return main + '. P pauses, R restarts.'


def reply_text(o, html):
    kind = o['kind']
    keys = {'arrows': 'the arrow keys', 'wasd': 'W, A, S and D', 'both': 'the arrow keys or WASD'}[o['controls']]
    intro = G.rng_choice(o, [f"Here's {o['title']}, a complete game in one HTML file. Open it in a browser to play.",
                             f"This is {o['title']}: everything (canvas, CSS and JavaScript) is in this one file.",
                             f"Here is {o['title']}, a {o['kind_word']} you can play right away in the browser."])
    if o.get('famous'):
        intro = f"Here's {o['title']}, an original {o['kind_word']} in that style, all in one HTML file."
    cols, rows = o.get('grid', (0, 0))
    notes = {
        'stacker': "Press Space or click to drop the sliding block. Whatever hangs over the edge is cut off, so the tower gets "
                   "narrower; a near-perfect drop keeps the full width and scores 2. Missing the tower ends the game.",
        'memory': f"Click two cards to flip them; a matching pair stays open and scores 10. There are {cols * rows // 2} pairs "
                  f"on a {cols} by {rows} grid. {keys[0].upper() + keys[1:]} move a cursor and Space flips too."
                  + (f" You have {o.get('timer')} seconds." if o.get('timer') else ' The clock counts up, with no time limit.'),
        'maze': f"Walk with {keys} from the top-left corner to the glowing exit before the {o.get('timer')} seconds run out. "
                "Every maze is generated fresh, and there is always exactly one way through.",
        'pads': f"Watch the four pads light up, then repeat the pattern by clicking them or with {keys} (up, right, down, left). "
                "Each round adds one step and plays a little faster; one wrong pad ends the game.",
        'golf': f"Aim with the mouse (the farther away, the harder the shot) and click to putt, or turn with left/right, set "
                f"power with up/down ({keys}) and press Space. The ball bounces off walls and slows down; {o.get('holes')} holes, "
                "and fewer strokes score more.",
        'climber': f"Steer with {keys}" + (' or the mouse' if 'mouse' in o['extras'] else '') +
                   ". You bounce off every platform you land on, the sides wrap around, and moving platforms show up as you "
                   "climb. Your score is how high you get; falling off the bottom ends the run.",
    }[kind]
    extras = []
    if 'best' in o['extras']:
        extras.append('your best score is saved in the browser')
    if 'touch' in o['extras']:
        extras.append('on-screen buttons work on phones')
    if 'sound' in o['extras']:
        extras.append('short beeps play for hits and points')
    if 'levels' in o['extras']:
        extras.append({'stacker': 'the level goes up every 10 blocks', 'memory': 'clearing the board deals a new one',
                       'maze': 'each exit leads to a new maze with less time',
                       'climber': 'platforms get narrower as you climb'}[kind])
    tail = ' P pauses and R restarts.' + (' Also: ' + '; '.join(extras) + '.' if extras else '')
    return f"{intro}\n\n```html\n{html}\n```\n\n{notes}{tail}"


def options(rng, kind):
    k = NEW_KINDS[kind]
    theme = rng.choice(list(THEMES))
    o = {'kind': kind, 'title': rng.choice(k['titles']), 'theme': theme, 'colors': THEMES[theme],
         'size': rng.choice(k['sizes']), 'controls': rng.choices(['arrows', 'wasd', 'both'], [5, 3, 3])[0],
         'speed': rng.choices(['slow', 'normal', 'fast'], [2, 5, 2])[0], 'lives': 3,
         'pick': rng.randrange(1000), 'extras': set()}
    for extra, chance in (('best', 0.35), ('touch', 0.2), ('sound', 0.3), ('levels', 0.3)):
        if rng.random() < chance:
            o['extras'].add(extra)
    if kind == 'stacker':
        o['block'], o['base'], o['ramp'] = rng.choice([20, 24, 28]), rng.choice([160, 200, 240]), rng.choice([5, 7, 9])
    if kind == 'memory':
        o['grid'] = rng.choice([(4, 3), (4, 4), (4, 4), (5, 4), (6, 4)])
        o['timer'] = rng.choice([None, None, 60, 90, 120])
    if kind == 'maze':
        o['grid'] = rng.choice([(10, 8), (14, 10), (16, 12), (20, 15)])
        o['timer'] = {10: 45, 14: 60, 16: 90, 20: 120}[o['grid'][0]]
    if kind == 'pads':
        o['extras'].add('sound')  # the tones are part of the game
        o['extras'].discard('levels')
    if kind == 'golf':
        o['holes'] = rng.choice([3, 5, 5, 9])
        o['extras'].discard('levels')
    if kind == 'climber':
        o['gap'], o['bounce'] = rng.choice([70, 80, 90]), rng.choice([620, 660, 700])
        if rng.random() < 0.3:
            o['extras'].add('mouse')
    o['slug'] = re.sub(r'[^a-z0-9]+', '-', o['title'].lower()).strip('-')
    o['kind_word'] = KIND_WORD[kind]
    return o


CONTROL_ASKS = {
    'stacker': ['press space or click to drop the block', 'space drops the block', 'click to place each block',
                'one button to drop'],
    'memory': ['click the cards to flip them', 'use the mouse', 'flip cards with a click', 'mouse and keyboard both work'],
    'pads': ['click the pads', 'use the mouse or the arrow keys', 'the arrow keys press the pads', 'clicking the colors'],
    'golf': ['aim with the mouse and click to shoot', 'mouse to aim, click to putt', 'arrow keys aim and space shoots'],
}


def request(rng, o):
    k = NEW_KINDS[o['kind']]
    kind = o['kind']
    name = rng.choice(k['names'])
    o['famous'] = bool(re.search(FAMOUS, name))
    bits = []
    if rng.random() < 0.8:
        bits.append(rng.choice(CONTROL_ASKS[kind]) if kind in CONTROL_ASKS else f"use {rng.choice(CONTROL_WORDS[o['controls']])}")
    if rng.random() < 0.4:
        word = rng.choice(THEME_WORDS[o['theme']])
        bits.append(word if re.search(r'colors|look|theme|white', word) else word + ' colors')
    if rng.random() < 0.3:
        bits.append(f"call it {o['title']}")
    if kind == 'memory':
        if rng.random() < 0.5:
            bits.append(f"a {o['grid'][0]} by {o['grid'][1]} grid")
        if o['timer'] and rng.random() < 0.8:
            bits.append(rng.choice([f"{o['timer']} second time limit", f"with a {o['timer']} second timer"]))
    if kind == 'maze' and rng.random() < 0.6:
        bits.append(rng.choice([f"{o['timer']} seconds to get out", f"a {o['timer']} second timer"]))
    if kind == 'golf' and rng.random() < 0.6:
        bits.append(f"{o['holes']} holes")
    if kind in ('stacker', 'pads') and o['speed'] != 'normal' and rng.random() < 0.6:
        bits.append({'slow': rng.choice(['make it slow and easy', 'not too fast']),
                     'fast': rng.choice(['make it fast', 'fast and hard'])}[o['speed']])
    words = {'best': ['save the high score', 'keep a best score', 'remember my high score'],
             'touch': ['add buttons for phones', 'make it work on mobile with touch buttons', 'on-screen controls for touch'],
             'sound': ['add sound effects', 'with beep sounds', 'play a sound when I score'],
             'levels': ['it should get harder over time', 'add levels', 'harder as I go'],
             'mouse': ['mouse control too', 'let me steer with the mouse']}
    for extra in sorted(o['extras']):
        if kind == 'pads' and extra == 'sound' and rng.random() < 0.6:
            continue  # pads always beep; the request need not say so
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


def build(count, seed=2911):
    rng = random.Random(seed)
    held = held_requests()
    held_sets = [set(h.split()) for h in held]
    rows, seen = [], set()
    kinds = list(NEW_KINDS)
    while len(rows) < count:
        kind = kinds[len(rows) % len(kinds)]
        o = options(rng, kind)
        text = request(rng, o)
        n = normal(text)
        if n in held or n in seen or any(len(set(n.split()) ^ h) <= 2 for h in held_sets):
            continue
        seen.add(n)
        o['help'] = controls_help(o)
        html = G.page(o)
        rows.append({'family': 'games', 'source': 'make_games_v2', 'kind': kind,
                     'options': {k: (sorted(v) if isinstance(v, set) else v) for k, v in o.items() if k != 'colors'},
                     'language': 'html',
                     'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': reply_text(o, html)}]})
    for i, r in enumerate(rows):
        r['split'] = 'validation' if i % 25 == 0 else 'train'
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--count', type=int, default=1500)
    parser.add_argument('--check', action='store_true', help='also run games of each kind in headless Chrome (offscreen)')
    parser.add_argument('--per-kind', type=int, default=6)
    args = parser.parse_args()
    rows = build(args.count)
    bad = G.node_check(rows)
    if args.check:
        bad += G.browser_check(rows, args.per_kind)
    if bad:
        raise SystemExit(f'{bad} games failed their checks; nothing written')
    with OUT.open('w', encoding='utf-8') as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + '\n')
    kinds = {k: sum(r['kind'] == k for r in rows) for k in NEW_KINDS}
    print(f"{len(rows):,} games ({sum(r['split'] == 'validation' for r in rows)} validation) -> {OUT}: {kinds}")


if __name__ == '__main__':
    main()
