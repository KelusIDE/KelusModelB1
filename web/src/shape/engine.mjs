// The Kelus shape language: a small program a model can write, and the code that turns it into a solid mesh.
//
// A program is a list of lines, each one changing the solid built so far, so any prefix of a program is still a valid
// program. All sizes are millimetres, Z points up, and nothing in the language can loop forever, read a file or reach
// the network: this file only ever reads numbers and words out of the text. Limits below keep a bad program from
// freezing the page.
//
//   # coffee mug                      a comment
//   add cyl 40 95                     add a solid
//   cut cyl 37 92 at 0 0 3            remove a solid
//   keep box 50 50 50                 keep only what is inside a solid
//   add box 5 40 8 around 12 at 30 0 0   copies around the Z axis
//
// Solids (sizes are positional; everything else is name=value or a modifier):
//   box W D H [round=R] [edge=R]      centred on X and Y, bottom at z=0. round: every edge. edge: upright edges only.
//   cyl R H [top=R2]                  cylinder or cone, bottom at z=0
//   ball R                            sphere centred at the origin
//   egg RX RY RZ                      ellipsoid centred at the origin
//   ring R r                          torus flat on the XY plane, centred at z=0
//   tube R r H                        pipe with outer radius R and inner radius r, bottom at z=0
//   poly N R H [top=R2]               regular N-sided prism or pyramid
//   star N R r H                      N-pointed star prism
//   gear T M H [bore=R]               spur gear with T teeth of module M
//   screw R P H                       threaded rod: radius R, pitch P
//   lathe r,z r,z ... [wall=T] [sharp=1]   spun profile, smooth unless sharp=1; wall hollows it, open at the top
//   shape x,y x,y ... H [twist=D] [taper=S] [edge=R]   extruded outline
//   pipe x,y,z x,y,z ... r=R [sharp=1]    a round bar along points, smooth unless sharp=1
//   text "WORD" SIZE H                extruded capital letters and digits, centred on X and Y
//
// A soft block is one blended solid, the way clay blends, for animals, toys and anything organic:
//   soft blend=4
//     ball 20 at 0 0 30
//     egg 25 20 18 at 0 0 15 [rot X Y Z]
//     limb 0,0,10 12 20,0,30 6        a tapered bar from point A radius r to point B radius s
//     minus ball 3 at 10 0 30         dig into the clay
//   end
//   Blocks can be followed by `add`, `cut` and `keep` lines like everything else.
//
// Modifiers, after any solid:
//   at X Y Z            move
//   rot X Y Z           rotate, in degrees, before moving
//   around N            N copies evenly around the Z axis
//   row N DX DY DZ      N copies, each moved by DX DY DZ
//   grid NX NY DX DY    NX by NY copies on a centred grid
//   mirror x|y|xy       the solid and its mirror image
//
// A last line can scale the finished object evenly:
//   fit z 50            50 mm tall
//   fit xy 120          120 mm across its longer side
//   scale 1.5           one and a half times the size
//
// Materials (Kani Shape 2): name a material once, then `use` it; every solid added after `use` gets it, and a newer
// solid takes its space from older ones of other materials (paint over paint). `cut` and `keep` act on all of them.
// Programs without these lines build one plain solid, as before. toGlb() exports the parts as a glTF 2.0 binary with
// PBR materials (metallic-roughness), for game engines and viewers.
//   mat body red metallic             NAME COLOR [FINISH] [metal=0-1] [rough=0-1] [alpha=0-1] [glow=COLOR]
//   mat glass sky glass               COLOR: a name from COLORS below or #rrggbb
//   use body                          FINISH: paint gloss matte plastic rubber metal chrome metallic glass wood
//                                             stone fabric leather ceramic glow
//   paint cyl 31 10 rot 0 90 0 at 100 0 55   recolour what is already inside a solid with the current material
//                                            (stripes, faces, decals); adds no shape

export const LIMITS = { lines: 200, numbers: 1200, size: 1000, copies: 256, softItems: 40, triangles: 800000, softCells: 3000000 };

export class ShapeError extends Error {
  constructor(line, message) {
    super(line ? `line ${line}: ${message}` : message);
    this.line = line;
  }
}

// Colours are sRGB; finishes are glTF metallic-roughness values.
export const COLORS = {
  white: '#f4f3ef', ivory: '#efe6cf', cream: '#f3e2b8', black: '#161616', charcoal: '#2e2f33', grey: '#8b8d91', gray: '#8b8d91',
  silver: '#c7cacf', red: '#c8281e', crimson: '#951b24', scarlet: '#e0362a', maroon: '#62161b', pink: '#f08cb4', rose: '#d9577c',
  magenta: '#c4307f', orange: '#ec7a1c', amber: '#f0a020', gold: '#e2a93b', yellow: '#f6d23c', lemon: '#f3e66a', lime: '#9ccf3a',
  green: '#3e9a3a', forest: '#255f2c', olive: '#6f7a32', mint: '#9de2c0', teal: '#1f8a87', cyan: '#3fc3d6', sky: '#8fd0f5',
  blue: '#2f63c8', navy: '#1b2b5a', cobalt: '#1f47a8', purple: '#7340b8', violet: '#9b6ce0', lavender: '#c3b2ef', brown: '#7a4a28',
  chocolate: '#4f2c17', tan: '#c9a074', beige: '#dcc8a5', sand: '#e2cc94', wood: '#9a6a3c', oak: '#b0814d', walnut: '#5e3c22',
  terracotta: '#c45f3b', copper: '#c06a3e', bronze: '#a5773a', brass: '#c9a54a', steel: '#9aa0a8', iron: '#5d6066', stone: '#9b978e', slate: '#5b6470',
  skin: '#f1c7a5', peach: '#f6b48c', coral: '#f0745f', ruby: '#b0123a', emerald: '#14905a', sapphire: '#1b4fb5', glass: '#cfe8f5',
  water: '#4aa8e0', ice: '#d6f0fb', snow: '#fbfcfd', grass: '#5aa437', leaf: '#4e8f2e', bark: '#5a3d26', fire: '#ff7a1a',
};
export const FINISHES = {
  paint: { metal: 0, rough: 0.4 }, gloss: { metal: 0, rough: 0.15 }, matte: { metal: 0, rough: 0.85 }, plastic: { metal: 0, rough: 0.45 },
  rubber: { metal: 0, rough: 0.95 }, metal: { metal: 1, rough: 0.35 }, chrome: { metal: 1, rough: 0.08 }, metallic: { metal: 0.6, rough: 0.3 },
  glass: { metal: 0, rough: 0.05, alpha: 0.35 }, wood: { metal: 0, rough: 0.75 }, stone: { metal: 0, rough: 0.9 }, fabric: { metal: 0, rough: 1 },
  leather: { metal: 0, rough: 0.6 }, ceramic: { metal: 0, rough: 0.25 }, glow: { metal: 0, rough: 0.5, glow: true },
};
const BASE_MATERIAL = { verb: 'mat', name: 'base', color: '#b9bcc2', finish: 'plastic', metal: 0, rough: 0.45, alpha: 1, glow: null };

function colorWord(word, line) {
  const hex = COLORS[word] ?? word;
  if (!/^#[0-9a-f]{6}$/i.test(hex)) throw new ShapeError(line, `unknown colour "${word}"`);
  return hex.toLowerCase();
}

function readMaterial(words, line) {
  const name = words[0]?.text;
  if (!name || !/^[a-z][a-z0-9_]{0,23}$/.test(name)) throw new ShapeError(line, 'mat needs a name: mat NAME COLOR [FINISH]');
  if (!words[1]) throw new ShapeError(line, 'mat needs a colour');
  const material = { verb: 'mat', name, color: colorWord(words[1].text, line), finish: 'paint', metal: 0, rough: 0.4, alpha: 1, glow: null, line };
  for (const word of words.slice(2)) {
    const option = /^(metal|rough|alpha|glow)=(.+)$/.exec(word.text);
    if (FINISHES[word.text]) {
      const finish = FINISHES[word.text];
      Object.assign(material, { finish: word.text, metal: finish.metal, rough: finish.rough, alpha: finish.alpha ?? 1 });
      if (finish.glow) material.glow = material.color;
    } else if (option && option[1] === 'glow') {
      material.glow = colorWord(option[2], line);
    } else if (option) {
      const value = number(option[2]);
      if (!(value >= 0 && value <= 1)) throw new ShapeError(line, `${option[1]} must be 0 to 1`);
      material[option[1]] = value;
    } else {
      throw new ShapeError(line, `unknown material word "${word.text}"`);
    }
  }
  return material;
}

const SOLIDS = new Set(['box', 'cyl', 'ball', 'egg', 'ring', 'tube', 'poly', 'star', 'gear', 'screw', 'lathe', 'shape', 'pipe', 'text']);
const VERBS = new Set(['add', 'cut', 'keep', 'paint']);
const NUMBER = /^[-+]?(\d+\.?\d*|\.\d+)$/;

function number(word) {
  return NUMBER.test(word) ? Number(word) : NaN;
}

function tokenize(text, line) {
  const out = [];
  const pattern = /"([^"]*)"|(\S+)/g;
  // "40, 150" means the point 40,150. Quoted words keep their commas.
  const joined = text.replace(/("[^"]*")|,\s+/g, (match, quoted) => quoted ?? ',');
  let found;
  while ((found = pattern.exec(joined))) out.push(found[1] !== undefined ? { text: found[1], quoted: true } : { text: found[2] });
  if (out.length > LIMITS.numbers) throw new ShapeError(line, 'too long');
  return out;
}

function pair(word, size, line) {
  const parts = word.split(',').map(number);
  if (parts.length !== size || parts.some(Number.isNaN)) throw new ShapeError(line, `expected ${size} numbers joined by commas, got ${word}`);
  return parts;
}

function readModifiers(words, start, item, line) {
  let i = start;
  const take = (name, count) => {
    const values = [];
    for (let k = 1; k <= count; k++) {
      const value = words[i + k] ? number(words[i + k].text) : NaN;
      if (Number.isNaN(value)) throw new ShapeError(line, `${name} needs ${count} number${count > 1 ? 's' : ''}`);
      values.push(value);
    }
    i += count + 1;
    return values;
  };
  while (i < words.length) {
    const word = words[i].text;
    if (word === 'at') item.at = take('at', 3);
    else if (word === 'rot') item.rot = take('rot', 3);
    else if (word === 'around') item.around = take('around', 1)[0];
    else if (word === 'row') item.row = take('row', 4);
    else if (word === 'grid') item.grid = take('grid', 4);
    else if (word === 'mirror') {
      const axis = words[i + 1]?.text;
      if (!['x', 'y', 'xy'].includes(axis)) throw new ShapeError(line, 'mirror needs x, y or xy');
      item.mirror = axis;
      i += 2;
    } else throw new ShapeError(line, `don't know "${word}"`);
  }
  const copies = (item.around ?? 1) * (item.row?.[0] ?? 1) * (item.grid ? item.grid[0] * item.grid[1] : 1) * (item.mirror === 'xy' ? 4 : item.mirror ? 2 : 1);
  if (copies > LIMITS.copies || copies < 1) throw new ShapeError(line, `${copies} copies is out of range`);
  for (const value of [item.around, item.row?.[0], item.grid?.[0], item.grid?.[1]]) {
    if (value !== undefined && (!Number.isInteger(value) || value < 1)) throw new ShapeError(line, 'copies must be a whole number');
  }
}

function readSolid(words, line) {
  const kind = words[0]?.text;
  if (!SOLIDS.has(kind)) throw new ShapeError(line, `don't know the solid "${kind ?? ''}"`);
  const item = { kind, line, sizes: [], points: [], options: {} };
  let i = 1;
  if (kind === 'text') {
    if (!words[1]?.quoted) throw new ShapeError(line, 'text needs words in quotes');
    item.text = words[1].text.toUpperCase().slice(0, 40);
    i = 2;
  }
  for (; i < words.length; i++) {
    const word = words[i].text;
    if (word === 'at' || word === 'rot' || word === 'around' || word === 'row' || word === 'grid' || word === 'mirror') break;
    const option = /^([a-z]+)=(.+)$/.exec(word);
    if (option) {
      const value = number(option[2]);
      if (Number.isNaN(value)) throw new ShapeError(line, `${option[1]} needs a number`);
      item.options[option[1]] = value;
    } else if (word.includes(',')) item.points.push(word);
    else {
      const value = number(word);
      if (Number.isNaN(value)) throw new ShapeError(line, `expected a number, got "${word}"`);
      item.sizes.push(value);
    }
  }
  readModifiers(words, i, item, line);
  check(item);
  return item;
}

const COUNTS = { box: 3, cyl: 2, ball: 1, egg: 3, ring: 2, tube: 3, poly: 3, star: 4, gear: 3, screw: 3, lathe: 0, shape: 1, pipe: 0, text: 2 };
const ALLOWED = { box: ['round', 'edge'], cyl: ['top'], poly: ['top'], gear: ['bore'], lathe: ['wall', 'sharp'], shape: ['twist', 'taper', 'edge'], pipe: ['r', 'sharp'] };

function check(item) {
  const { kind, line, sizes, options, points } = item;
  if (sizes.length !== COUNTS[kind]) throw new ShapeError(line, `${kind} needs ${COUNTS[kind]} size${COUNTS[kind] === 1 ? '' : 's'}, got ${sizes.length}`);
  for (const name of Object.keys(options)) if (!ALLOWED[kind]?.includes(name)) throw new ShapeError(line, `${kind} has no option ${name}`);
  for (const value of [...sizes, ...Object.values(options)]) if (Math.abs(value) > LIMITS.size) throw new ShapeError(line, `${value} is too big (the limit is ${LIMITS.size} mm)`);
  const whole = { poly: 0, star: 0, gear: 0 }[kind] === 0;
  if (whole && !Number.isInteger(sizes[0])) throw new ShapeError(line, `${kind} needs a whole number first`);
  if (kind === 'poly' && (sizes[0] < 3 || sizes[0] > 64)) throw new ShapeError(line, 'poly needs 3 to 64 sides');
  if (kind === 'star' && (sizes[0] < 3 || sizes[0] > 64)) throw new ShapeError(line, 'star needs 3 to 64 points');
  if (kind === 'gear' && (sizes[0] < 6 || sizes[0] > 200)) throw new ShapeError(line, 'gear needs 6 to 200 teeth');
  const positive = { box: [0, 1, 2], cyl: [0, 1], ball: [0], egg: [0, 1, 2], ring: [0, 1], tube: [0, 1, 2], poly: [1, 2], star: [1, 2, 3], gear: [1, 2], screw: [0, 1, 2], shape: [0], text: [0, 1] }[kind] ?? [];
  for (const index of positive) if (!(sizes[index] > 0)) throw new ShapeError(line, `${kind} size ${index + 1} must be above zero`);
  if (kind === 'ring' && sizes[1] >= sizes[0]) throw new ShapeError(line, 'ring needs its big radius above its small radius');
  if (kind === 'tube' && sizes[1] >= sizes[0]) throw new ShapeError(line, 'tube needs its outer radius above its inner radius');
  if (kind === 'star' && sizes[2] >= sizes[1]) throw new ShapeError(line, 'star needs its outer radius above its inner radius');
  if (kind === 'lathe') {
    item.points = points.map(word => pair(word, 2, line));
    if (item.points.length < 2) throw new ShapeError(line, 'lathe needs at least 2 points');
    if (item.points.some(p => p[0] < 0)) throw new ShapeError(line, 'lathe radius cannot be negative');
  } else if (kind === 'shape') {
    item.points = points.map(word => pair(word, 2, line));
    if (item.points.length < 3) throw new ShapeError(line, 'shape needs at least 3 points');
  } else if (kind === 'pipe') {
    item.points = points.map(word => pair(word, 3, line));
    if (item.points.length < 2) throw new ShapeError(line, 'pipe needs at least 2 points');
    if (!(options.r > 0)) throw new ShapeError(line, 'pipe needs r=');
  } else if (points.length) throw new ShapeError(line, `${kind} takes no points`);
  for (const p of item.points) for (const value of p) if (Math.abs(value) > LIMITS.size) throw new ShapeError(line, `${value} is too big`);
}

const SOFT_KINDS = new Set(['ball', 'egg', 'limb']);

function readSoftItem(words, line) {
  const minus = words[0]?.text === 'minus';
  const rest = minus ? words.slice(1) : words;
  const kind = rest[0]?.text;
  if (!SOFT_KINDS.has(kind)) throw new ShapeError(line, `a soft block holds ball, egg and limb, not "${kind ?? ''}"`);
  const item = { kind, line, minus, sizes: [], options: {} };
  let i = 1;
  if (kind === 'limb') {
    if (rest.length < 5) throw new ShapeError(line, 'limb needs point radius point radius');
    item.a = pair(rest[1].text, 3, line);
    item.ra = number(rest[2].text);
    item.b = pair(rest[3].text, 3, line);
    item.rb = number(rest[4].text);
    if (!(item.ra > 0) || !(item.rb > 0)) throw new ShapeError(line, 'limb radius must be above zero');
    i = 5;
  } else {
    const count = kind === 'ball' ? 1 : 3;
    for (let k = 0; k < count; k++) {
      const value = rest[i] ? number(rest[i].text) : NaN;
      if (!(value > 0)) throw new ShapeError(line, `${kind} needs ${count} size${count > 1 ? 's' : ''} above zero`);
      item.sizes.push(value);
      i++;
    }
  }
  readModifiers(rest, i, item, line);
  if (item.around || item.row || item.grid) throw new ShapeError(line, 'soft parts take at, rot and mirror only');
  for (const value of [...item.sizes, ...(item.at ?? []), ...(item.a ?? []), ...(item.b ?? []), item.ra ?? 0, item.rb ?? 0]) {
    if (Math.abs(value) > LIMITS.size) throw new ShapeError(line, `${value} is too big`);
  }
  return item;
}

export function parse(source) {
  const lines = String(source).split('\n');
  if (lines.length > LIMITS.lines) throw new ShapeError(0, `more than ${LIMITS.lines} lines`);
  const steps = [];
  let soft = null;
  lines.forEach((raw, index) => {
    const line = index + 1;
    const text = raw.replace(/#.*$/, '').trim();
    if (!text) return;
    const words = tokenize(text, line);
    if (soft) {
      if (words[0].text === 'end') {
        if (!soft.items.length) throw new ShapeError(line, 'soft block is empty');
        steps.push(soft);
        soft = null;
        return;
      }
      if (soft.items.length >= LIMITS.softItems) throw new ShapeError(line, `a soft block holds at most ${LIMITS.softItems} parts`);
      soft.items.push(readSoftItem(words, line));
      return;
    }
    const verb = words[0].text;
    if (verb === 'soft') {
      const option = words[1] && /^blend=(.+)$/.exec(words[1].text);
      const blend = option ? number(option[1]) : 3;
      if (!(blend >= 0) || blend > 100) throw new ShapeError(line, 'blend must be 0 to 100');
      soft = { verb: 'add', kind: 'soft', blend, items: [], line };
      return;
    }
    if (verb === 'scale') {
      const size = words[1] ? number(words[1].text) : NaN;
      if (!(size > 0) || size > 100) throw new ShapeError(line, 'scale needs a number from 0 to 100');
      steps.push({ verb, size, line });
      return;
    }
    if (verb === 'fit') {
      const axis = words[1]?.text, size = words[2] ? number(words[2].text) : NaN;
      if (!['z', 'xy'].includes(axis) || !(size > 0) || size > LIMITS.size) throw new ShapeError(line, 'fit needs z or xy and a size');
      steps.push({ verb, axis, size, line });
      return;
    }
    if (verb === 'mat') {
      steps.push(readMaterial(words.slice(1), line));
      return;
    }
    if (verb === 'use') {
      const name = words[1]?.text;
      if (!name || !/^[a-z][a-z0-9_]{0,23}$/.test(name)) throw new ShapeError(line, 'use needs a material name');
      steps.push({ verb, name, line });
      return;
    }
    if (!VERBS.has(verb)) throw new ShapeError(line, `a line starts with add, cut, keep, soft, fit, scale, mat or use, not "${verb}"`);
    steps.push({ verb, ...readSolid(words.slice(1), line) });
  });
  if (soft) {
    // A soft block cut off before `end` is still a usable program.
    if (soft.items.length) steps.push(soft);
  }
  return steps;
}

// Catmull-Rom through the points, keeping the first and last.
function spline(points, perSegment = 10) {
  if (points.length < 3) return points.map(p => [...p]);
  const out = [];
  const size = points[0].length;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(i - 1, 0)], p1 = points[i], p2 = points[i + 1], p3 = points[Math.min(i + 2, points.length - 1)];
    for (let s = 0; s < perSegment; s++) {
      const t = s / perSegment, t2 = t * t, t3 = t2 * t;
      const point = [];
      for (let k = 0; k < size; k++) {
        point.push(0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t3));
      }
      out.push(point);
    }
  }
  out.push([...points[points.length - 1]]);
  return out;
}

// Strokes on a grid 4 wide and 6 tall; each glyph is a list of polylines.
const FONT = {
  A: [[[0, 0], [2, 6], [4, 0]], [[1, 2.4], [3, 2.4]]], B: [[[0, 0], [0, 6], [3, 6], [4, 5], [4, 4], [3, 3.2], [0, 3.2]], [[3, 3.2], [4, 2.4], [4, 1], [3, 0], [0, 0]]],
  C: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0], [3, 0], [4, 1]]], D: [[[0, 0], [0, 6], [2.5, 6], [4, 4.5], [4, 1.5], [2.5, 0], [0, 0]]],
  E: [[[4, 0], [0, 0], [0, 6], [4, 6]], [[0, 3], [3, 3]]], F: [[[0, 0], [0, 6], [4, 6]], [[0, 3], [3, 3]]],
  G: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0], [3, 0], [4, 1], [4, 3], [2.4, 3]]], H: [[[0, 0], [0, 6]], [[4, 0], [4, 6]], [[0, 3], [4, 3]]],
  I: [[[1, 0], [3, 0]], [[1, 6], [3, 6]], [[2, 0], [2, 6]]], J: [[[1, 6], [4, 6]], [[3, 6], [3, 1], [2, 0], [1, 0], [0, 1]]],
  K: [[[0, 0], [0, 6]], [[4, 6], [0, 2.4]], [[1.4, 3.4], [4, 0]]], L: [[[0, 6], [0, 0], [4, 0]]], M: [[[0, 0], [0, 6], [2, 2.6], [4, 6], [4, 0]]],
  N: [[[0, 0], [0, 6], [4, 0], [4, 6]]], O: [[[1, 0], [0, 1], [0, 5], [1, 6], [3, 6], [4, 5], [4, 1], [3, 0], [1, 0]]],
  P: [[[0, 0], [0, 6], [3, 6], [4, 5], [4, 3.6], [3, 2.6], [0, 2.6]]], Q: [[[1, 0], [0, 1], [0, 5], [1, 6], [3, 6], [4, 5], [4, 1], [3, 0], [1, 0]], [[2.4, 1.6], [4, 0]]],
  R: [[[0, 0], [0, 6], [3, 6], [4, 5], [4, 3.6], [3, 2.6], [0, 2.6]], [[2, 2.6], [4, 0]]], S: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 4], [1, 3], [3, 3], [4, 2], [4, 1], [3, 0], [1, 0], [0, 1]]],
  T: [[[0, 6], [4, 6]], [[2, 6], [2, 0]]], U: [[[0, 6], [0, 1], [1, 0], [3, 0], [4, 1], [4, 6]]], V: [[[0, 6], [2, 0], [4, 6]]],
  W: [[[0, 6], [1, 0], [2, 3.6], [3, 0], [4, 6]]], X: [[[0, 0], [4, 6]], [[0, 6], [4, 0]]], Y: [[[0, 6], [2, 3], [4, 6]], [[2, 3], [2, 0]]], Z: [[[0, 6], [4, 6], [0, 0], [4, 0]]],
  0: [[[1, 0], [0, 1], [0, 5], [1, 6], [3, 6], [4, 5], [4, 1], [3, 0], [1, 0]], [[1, 1.4], [3, 4.6]]], 1: [[[1, 4.6], [2.4, 6], [2.4, 0]], [[1, 0], [3.8, 0]]],
  2: [[[0, 5], [1, 6], [3, 6], [4, 5], [4, 3.6], [0, 0], [4, 0]]], 3: [[[0, 5], [1, 6], [3, 6], [4, 5], [4, 4], [3, 3.2], [1.6, 3.2]], [[3, 3.2], [4, 2.4], [4, 1], [3, 0], [1, 0], [0, 1]]],
  4: [[[3, 0], [3, 6], [0, 2], [4, 2]]], 5: [[[4, 6], [0, 6], [0, 3.4], [3, 3.4], [4, 2.4], [4, 1], [3, 0], [1, 0], [0, 1]]],
  6: [[[4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0], [3, 0], [4, 1], [4, 2.4], [3, 3.4], [0, 3.4]]], 7: [[[0, 6], [4, 6], [1.4, 0]]],
  8: [[[1, 3.2], [0, 4], [0, 5], [1, 6], [3, 6], [4, 5], [4, 4], [3, 3.2], [1, 3.2], [0, 2.4], [0, 1], [1, 0], [3, 0], [4, 1], [4, 2.4], [3, 3.2]]],
  9: [[[0, 1], [1, 0], [3, 0], [4, 1], [4, 5], [3, 6], [1, 6], [0, 5], [0, 3.6], [1, 2.6], [4, 2.6]]],
  '-': [[[0.6, 3], [3.4, 3]]], '.': [[[1.8, 0], [2.2, 0]]], '!': [[[2, 2], [2, 6]], [[1.8, 0], [2.2, 0]]], '+': [[[0.6, 3], [3.4, 3]], [[2, 1.6], [2, 4.4]]],
  '&': [[[4, 0], [1, 4.4], [1, 5.2], [1.8, 6], [2.6, 5.2], [2.6, 4.4], [0, 2], [0, 1], [1, 0], [2.4, 0], [4, 2.2]]],
};

export async function createEngine(Module) {
  const wasm = await Module();
  wasm.setup();
  const { Manifold, CrossSection } = wasm;
  wasm.setMinCircularAngle?.(3);
  wasm.setMinCircularEdgeLength?.(0.4);
  const garbage = [];
  const keep = value => { garbage.push(value); return value; };
  const clean = () => { while (garbage.length) { try { garbage.pop().delete(); } catch { /* already gone */ } } };

  // The top scale must be a pair: this library reads a lone number as [number, 0] and flattens the top in Y.
  const prism = (section, height, options = {}) => {
    const taper = options.taper ?? 1;
    return keep(Manifold.extrude(section, height, options.divisions ?? 0, options.twist ?? 0, [taper, taper]));
  };

  const roundedBox = (w, d, h, r) => {
    const radius = Math.min(r, w / 2 - 0.01, d / 2 - 0.01, h / 2 - 0.01);
    const points = [];
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      const ball = keep(Manifold.sphere(radius, 48));
      points.push(keep(ball.translate([x * (w / 2 - radius), y * (d / 2 - radius), h / 2 + z * (h / 2 - radius)])));
    }
    return keep(Manifold.hull(points));
  };

  const edgedSection = (section, r) => keep(keep(section.offset(-r, 'Round')).offset(r, 'Round'));

  const gearOutline = (teeth, module) => {
    // Involute teeth with a standard 20 degree pressure angle.
    const pitch = teeth * module / 2, base = pitch * Math.cos(20 * Math.PI / 180), tip = pitch + module, root = Math.max(pitch - 1.25 * module, 0.5);
    const involute = r => { const ratio = Math.max(r, base) / base; return Math.sqrt(ratio * ratio - 1) - Math.acos(1 / ratio); };
    const halfPitch = Math.PI / (2 * teeth) + involute(pitch);
    const points = [];
    const flank = [];
    const start = Math.max(base, root);
    for (let k = 0; k <= 6; k++) flank.push(start + (tip - start) * k / 6);
    for (let t = 0; t < teeth; t++) {
      const centre = 2 * Math.PI * t / teeth;
      points.push([root * Math.cos(centre - halfPitch - 0.02), root * Math.sin(centre - halfPitch - 0.02)]);
      for (const r of flank) { const a = centre - halfPitch + involute(r); points.push([r * Math.cos(a), r * Math.sin(a)]); }
      for (const r of [...flank].reverse()) { const a = centre + halfPitch - involute(r); points.push([r * Math.cos(a), r * Math.sin(a)]); }
      points.push([root * Math.cos(centre + halfPitch + 0.02), root * Math.sin(centre + halfPitch + 0.02)]);
    }
    return points;
  };

  const lathe = item => {
    const given = item.points;
    const lowest = Math.min(...given.map(p => p[1])), highest = Math.max(...given.map(p => p[1]));
    let points = item.options.sharp ? given.map(p => [...p]) : spline(given, 12);
    // A spline can swing past its points; keep the height that was asked for.
    points = points.map(([r, z]) => [Math.max(r, 0), Math.min(highest, Math.max(lowest, z))]);
    const topRadius = points[points.length - 1][0];
    if (points[0][0] > 0) points.unshift([0, points[0][1]]);
    if (points[points.length - 1][0] > 0) points.push([0, points[points.length - 1][1]]);
    const outline = keep(new CrossSection([points], 'NonZero'));
    const wall = item.options.wall;
    if (!(wall > 0)) return keep(Manifold.revolve(outline, 0, 360));
    // Offset the profile and its mirror image together, so no thin pin is left standing on the axis.
    const inner = keep(keep(outline.add(keep(outline.mirror([1, 0])))).offset(-wall, 'Round'));
    if (inner.isEmpty()) return keep(Manifold.revolve(outline, 0, 360));
    let body = keep(outline.subtract(inner));
    // Open the top: remove the cap above the inside, as wide as the inside is at its highest point.
    if (topRadius > 0) {
      const top = inner.bounds().max[1];
      const strip = keep(keep(CrossSection.square([topRadius * 4, 0.05], true)).translate([0, top - 0.03]));
      const reach = keep(inner.intersect(strip)).bounds().max[0];
      if (reach > 0) {
        const opening = keep(keep(CrossSection.square([reach + 1, highest - top + 2])).translate([-1, top - 0.02]));
        body = keep(body.subtract(opening));
      }
    }
    return keep(Manifold.revolve(body, 0, 360));
  };

  const pipe = item => {
    const r = item.options.r;
    const points = item.options.sharp ? item.points : spline(item.points, 8);
    const parts = [];
    const ball = keep(Manifold.sphere(r, 32));
    for (let i = 0; i + 1 < points.length; i++) {
      parts.push(keep(Manifold.hull([keep(ball.translate(points[i])), keep(ball.translate(points[i + 1]))])));
    }
    return keep(Manifold.union(parts));
  };

  const textSolid = item => {
    const [size, height] = item.sizes;
    const scale = size / 6, stroke = size * 0.09, gap = 1.4 * scale, step = 4 * scale + gap;
    const chars = [...item.text];
    const parts = [];
    let x = -(chars.length * step - gap) / 2;
    for (const char of chars) {
      for (const line of FONT[char] ?? []) {
        for (let i = 0; i + 1 < line.length; i++) {
          const a = [x + line[i][0] * scale, line[i][1] * scale - size / 2], b = [x + line[i + 1][0] * scale, line[i + 1][1] * scale - size / 2];
          const dot = keep(CrossSection.circle(stroke, 16));
          parts.push(keep(CrossSection.hull([keep(dot.translate(a)), keep(dot.translate(b))])));
        }
      }
      x += step;
    }
    if (!parts.length) throw new ShapeError(item.line, 'text has no letters or digits');
    return prism(keep(CrossSection.union(parts)), height);
  };

  const build = item => {
    const s = item.sizes, o = item.options;
    switch (item.kind) {
      case 'box': {
        if (o.round > 0) return roundedBox(s[0], s[1], s[2], o.round);
        const section = keep(CrossSection.square([s[0], s[1]], true));
        return prism(o.edge > 0 ? edgedSection(section, Math.min(o.edge, s[0] / 2 - 0.01, s[1] / 2 - 0.01)) : section, s[2]);
      }
      case 'cyl': return keep(Manifold.cylinder(s[1], s[0], o.top ?? s[0]));
      case 'ball': return keep(Manifold.sphere(s[0], 96));
      case 'egg': return keep(keep(Manifold.sphere(1, 96)).scale([s[0], s[1], s[2]]));
      case 'ring': return keep(Manifold.revolve(keep(CrossSection.circle(s[1], 32).translate([s[0], 0])), 0, 360));
      case 'tube': return keep(keep(Manifold.cylinder(s[2], s[0])).subtract(keep(keep(Manifold.cylinder(s[2] + 2, s[1])).translate([0, 0, -1]))));
      case 'poly': return keep(Manifold.cylinder(s[2], s[1], o.top ?? s[1], s[0]));
      case 'star': {
        const points = [];
        for (let i = 0; i < s[0] * 2; i++) {
          const a = Math.PI * i / s[0] + Math.PI / 2, r = i % 2 ? s[2] : s[1];
          points.push([r * Math.cos(a), r * Math.sin(a)]);
        }
        return prism(keep(new CrossSection([points], 'NonZero')), s[3]);
      }
      case 'gear': {
        const body = prism(keep(new CrossSection([gearOutline(s[0], s[1])], 'NonZero')), s[2]);
        if (!(o.bore > 0)) return body;
        return keep(body.subtract(keep(keep(Manifold.cylinder(s[2] + 2, o.bore)).translate([0, 0, -1]))));
      }
      case 'screw': {
        // A circle set off-centre and twisted as it rises makes a one-start thread.
        const depth = Math.min(s[1] * 0.45, s[0] * 0.3), turns = s[2] / s[1];
        const section = keep(keep(CrossSection.circle(s[0] - depth / 2, 64)).translate([depth / 2, 0]));
        const body = keep(Manifold.extrude(section, s[2], Math.ceil(turns * 48), 360 * turns));
        return body;
      }
      case 'lathe': return lathe(item);
      case 'shape': {
        let section = keep(new CrossSection([item.points], 'NonZero'));
        if (o.edge > 0) section = edgedSection(section, o.edge);
        const twist = o.twist ?? 0;
        return prism(section, s[0], { twist, taper: o.taper ?? 1, divisions: twist ? Math.ceil(Math.abs(twist) / 3) : 0 });
      }
      case 'pipe': return pipe(item);
      case 'text': return textSolid(item);
      default: throw new ShapeError(item.line, `don't know ${item.kind}`);
    }
  };

  const copies = (solid, item) => {
    let result = solid;
    if (item.rot) result = keep(result.rotate(item.rot));
    if (item.at) result = keep(result.translate(item.at));
    const list = [result];
    const spread = maker => {
      const out = [];
      for (const part of list) out.push(...maker(part));
      list.length = 0;
      list.push(...out);
    };
    if (item.mirror) spread(part => {
      const out = [part];
      if (item.mirror.includes('x')) for (const p of [...out]) out.push(keep(p.mirror([1, 0, 0])));
      if (item.mirror.includes('y')) for (const p of [...out]) out.push(keep(p.mirror([0, 1, 0])));
      return out;
    });
    if (item.row) spread(part => Array.from({ length: item.row[0] }, (_, i) => keep(part.translate([item.row[1] * i, item.row[2] * i, item.row[3] * i]))));
    if (item.grid) spread(part => {
      const [nx, ny, dx, dy] = item.grid, out = [];
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) out.push(keep(part.translate([(i - (nx - 1) / 2) * dx, (j - (ny - 1) / 2) * dy, 0])));
      return out;
    });
    if (item.around) spread(part => Array.from({ length: item.around }, (_, i) => keep(part.rotate([0, 0, 360 * i / item.around]))));
    return list.length === 1 ? list[0] : keep(Manifold.union(list));
  };

  // Soft blocks: distance to each part, blended, then turned into a surface.
  const softDistance = item => {
    if (item.kind === 'limb') {
      const [ax, ay, az] = item.a, [bx, by, bz] = item.b, { ra, rb } = item;
      const dx = bx - ax, dy = by - ay, dz = bz - az, len2 = dx * dx + dy * dy + dz * dz;
      return (x, y, z) => {
        const px = x - ax, py = y - ay, pz = z - az;
        const t = len2 > 0 ? Math.min(1, Math.max(0, (px * dx + py * dy + pz * dz) / len2)) : 0;
        const ex = px - dx * t, ey = py - dy * t, ez = pz - dz * t;
        return Math.sqrt(ex * ex + ey * ey + ez * ez) - (ra + (rb - ra) * t);
      };
    }
    const [cx, cy, cz] = item.at ?? [0, 0, 0];
    const [rx, ry, rz] = item.kind === 'ball' ? [item.sizes[0], item.sizes[0], item.sizes[0]] : item.sizes;
    let axes = null;
    if (item.rot && item.rot.some(Boolean)) {
      const [a, b, c] = item.rot.map(d => d * Math.PI / 180);
      const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), cc = Math.cos(c), sc = Math.sin(c);
      // Inverse of Rz * Ry * Rx, which is how Manifold applies x, y, z rotations.
      axes = [cb * cc, cb * sc, -sb, sa * sb * cc - ca * sc, sa * sb * sc + ca * cc, sa * cb, ca * sb * cc + sa * sc, ca * sb * sc - sa * cc, ca * cb];
    }
    const smallest = Math.min(rx, ry, rz);
    return (x, y, z) => {
      let px = x - cx, py = y - cy, pz = z - cz;
      if (axes) {
        const qx = axes[0] * px + axes[1] * py + axes[2] * pz, qy = axes[3] * px + axes[4] * py + axes[5] * pz, qz = axes[6] * px + axes[7] * py + axes[8] * pz;
        px = qx; py = qy; pz = qz;
      }
      const ux = px / rx, uy = py / ry, uz = pz / rz;
      const k1 = Math.sqrt(ux * ux + uy * uy + uz * uz);
      // A close estimate of the distance to an ellipsoid; exact for balls.
      if (rx === ry && ry === rz) return k1 * rx - rx;
      if (k1 < 1e-6) return -smallest;
      const vx = ux / rx, vy = uy / ry, vz = uz / rz;
      const k2 = Math.sqrt(vx * vx + vy * vy + vz * vz);
      return k1 * (k1 - 1) / k2;
    };
  };

  const softBounds = item => {
    if (item.kind === 'limb') {
      const r = Math.max(item.ra, item.rb);
      return [Math.min(item.a[0], item.b[0]) - r, Math.min(item.a[1], item.b[1]) - r, Math.min(item.a[2], item.b[2]) - r,
        Math.max(item.a[0], item.b[0]) + r, Math.max(item.a[1], item.b[1]) + r, Math.max(item.a[2], item.b[2]) + r];
    }
    const [cx, cy, cz] = item.at ?? [0, 0, 0];
    const r = Math.max(...item.sizes);
    return [cx - r, cy - r, cz - r, cx + r, cy + r, cz + r];
  };

  const mirrorSoft = items => {
    const out = [];
    for (const item of items) {
      out.push(item);
      if (!item.mirror) continue;
      for (const axis of item.mirror) {
        const index = axis === 'x' ? 0 : 1;
        for (const source of out.filter(p => p.line === item.line)) {
          const copy = { ...source };
          const flip = p => { const q = [...p]; q[index] = -q[index]; return q; };
          if (copy.at) copy.at = flip(copy.at);
          if (copy.a) { copy.a = flip(copy.a); copy.b = flip(copy.b); }
          if (copy.rot) {
            // Mirroring across X or Y flips the two rotations about the other axes.
            copy.rot = index === 0 ? [copy.rot[0], -copy.rot[1], -copy.rot[2]] : [-copy.rot[0], copy.rot[1], -copy.rot[2]];
          }
          out.push(copy);
        }
      }
    }
    return out;
  };

  const softSolid = (step, detail) => {
    const items = mirrorSoft(step.items);
    const solid = items.filter(i => !i.minus), holes = items.filter(i => i.minus);
    if (!solid.length) throw new ShapeError(step.line, 'a soft block needs something to dig into');
    const blend = step.blend;
    const bounds = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (const item of solid) {
      const b = softBounds(item);
      for (let k = 0; k < 3; k++) { bounds[k] = Math.min(bounds[k], b[k]); bounds[k + 3] = Math.max(bounds[k + 3], b[k + 3]); }
    }
    const pad = blend + 1;
    const min = [bounds[0] - pad, bounds[1] - pad, bounds[2] - pad], max = [bounds[3] + pad, bounds[4] + pad, bounds[5] + pad];
    const volume = (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]);
    const edge = Math.max(detail, Math.cbrt(volume / LIMITS.softCells));
    const solids = solid.map(softDistance), cuts = holes.map(softDistance);
    const smin = (a, b, k) => {
      if (k <= 0) return Math.min(a, b);
      const h = Math.max(k - Math.abs(a - b), 0) / k;
      return Math.min(a, b) - h * h * k * 0.25;
    };
    // Manifold's level set counts positive as inside.
    const sdf = ([x, y, z]) => {
      let d = solids[0](x, y, z);
      for (let i = 1; i < solids.length; i++) d = smin(d, solids[i](x, y, z), blend);
      for (const cut of cuts) d = -smin(-d, cut(x, y, z), blend * 0.5);
      return -d;
    };
    return keep(Manifold.levelSet(sdf, { min, max }, edge));
  };

  // Runs a program. `detail` is the triangle edge for soft blocks: small is finer and slower.
  // `simplify`: painted programs only, how far (as a share of the object's largest side) a simplified surface may move.
  function run(source, { detail = 0.6, simplify = 0.0015 } = {}) {
    const steps = typeof source === 'string' ? parse(source) : source;
    if (!steps.length) throw new ShapeError(0, 'the program is empty');
    try {
      // One solid per material; a program without materials has only `base` and builds exactly as before.
      const materials = new Map([['base', BASE_MATERIAL]]), parts = new Map();
      let paint = 'base', painted = false;
      let fit = null, times = 1;
      for (const step of steps) {
        if (step.verb === 'fit') { fit = step; continue; }
        if (step.verb === 'scale') { times *= step.size; continue; }
        if (step.verb === 'mat') { materials.set(step.name, step); painted = true; continue; }
        if (step.verb === 'use') {
          if (!materials.has(step.name)) throw new ShapeError(step.line, `no material named "${step.name}" yet`);
          paint = step.name;
          continue;
        }
        const solid = step.kind === 'soft' ? softSolid(step, detail) : copies(build(step), step);
        if (step.verb === 'add') {
          for (const [name, part] of parts) if (name !== paint) parts.set(name, keep(part.subtract(solid)));  // paint over paint
          parts.set(paint, parts.has(paint) ? keep(parts.get(paint).add(solid)) : solid);
        } else if (!parts.size) throw new ShapeError(step.line, `nothing to ${step.verb} from yet`);
        else if (step.verb === 'paint') {
          let inside = null;
          for (const [name, part] of parts) {
            if (name === paint) continue;
            const piece = keep(part.intersect(solid));
            if (piece.isEmpty()) continue;
            inside = inside ? keep(inside.add(piece)) : piece;
            parts.set(name, keep(part.subtract(solid)));
          }
          if (inside) parts.set(paint, parts.has(paint) ? keep(parts.get(paint).add(inside)) : inside);
        }
        else for (const [name, part] of parts) parts.set(name, keep(step.verb === 'cut' ? part.subtract(solid) : part.intersect(solid)));
        let triangles = 0;
        for (const part of parts.values()) triangles += part.numTri();
        if (triangles > LIMITS.triangles) throw new ShapeError(step.line, `more than ${LIMITS.triangles} triangles`);
      }
      if (!parts.size) throw new ShapeError(0, 'nothing is left');
      let current = null;
      for (const part of parts.values()) current = current ? keep(current.add(part)) : part;
      const status = current.status();
      if (status !== 'NoError') throw new ShapeError(0, `the mesh failed: ${status}`);
      if (current.isEmpty()) throw new ShapeError(0, 'nothing is left');
      let factor = times;
      if (fit) {
        const box = current.boundingBox();
        const have = fit.axis === 'z' ? box.max[2] - box.min[2] : Math.max(box.max[0] - box.min[0], box.max[1] - box.min[1]);
        if (have > 0) factor *= fit.size / have;
      }
      if (factor !== 1) current = keep(current.scale(factor));
      // Booleans can leave a sliver with no volume; a print has no use for it.
      const slivers = current.decompose();
      for (const piece of slivers) keep(piece);
      const solid = slivers.filter(piece => Math.abs(piece.volume()) > 0.001);
      if (solid.length && solid.length < slivers.length) current = keep(Manifold.compose(solid));
      // Sit on the print bed, centred.
      const box = current.boundingBox();
      const placed = keep(current.translate([-(box.min[0] + box.max[0]) / 2, -(box.min[1] + box.max[1]) / 2, -box.min[2]]));
      // Copy at once: these arrays can sit on the WebAssembly heap, which later calls reuse.
      const mesh = placed.getMesh();
      const triangles = Uint32Array.from(mesh.triVerts), width = mesh.numProp;
      const vertices = new Float32Array(mesh.numVert * 3);
      for (let i = 0; i < mesh.numVert; i++) for (let k = 0; k < 3; k++) vertices[i * 3 + k] = mesh.vertProperties[i * width + k];
      const bodies = placed.decompose();
      for (const body of bodies) keep(body);
      const pieces = bodies.map(body => { const b = body.boundingBox(); return { volume: body.volume(), min: b.min, max: b.max }; });
      const final = placed.boundingBox();
      // Painted parts, moved and scaled like the whole; tiny boolean slivers dropped.
      const layers = [];
      if (painted) {
        const shift = [-(box.min[0] + box.max[0]) / 2, -(box.min[1] + box.max[1]) / 2, -box.min[2]];
        const tolerance = simplify * Math.max(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]);
        for (const [name, part] of parts) {
          let piece = factor !== 1 ? keep(part.scale(factor)) : part;
          piece = keep(piece.translate(shift));
          if (tolerance > 0) piece = keep(piece.simplify(tolerance));  // game-sized meshes
          const bits = piece.decompose();
          for (const bit of bits) keep(bit);
          const solid = bits.filter(bit => Math.abs(bit.volume()) > 0.001);
          if (!solid.length) continue;
          if (solid.length < bits.length) piece = keep(Manifold.compose(solid));
          const m = piece.getMesh(), stride = m.numProp;
          const v = new Float32Array(m.numVert * 3);
          for (let i = 0; i < m.numVert; i++) for (let k = 0; k < 3; k++) v[i * 3 + k] = m.vertProperties[i * stride + k];
          const { verb, line, ...material } = materials.get(name);
          layers.push({ name, material: { ...material, name }, vertices: v, triangles: Uint32Array.from(m.triVerts) });
        }
      }
      return {
        vertices, triangles, layers,
        info: {
          triangles: triangles.length / 3, parts: bodies.length, pieces, genus: placed.genus(), volume: placed.volume(), area: placed.surfaceArea(),
          size: [final.max[0] - final.min[0], final.max[1] - final.min[1], final.max[2] - final.min[2]], watertight: status === 'NoError',
          materials: layers.length,
        },
      };
    } finally {
      clean();
    }
  }

  return { run, parse };
}

// A binary STL: 80 byte header, a count, then 50 bytes per triangle.
// For drawing: every triangle corner gets its own normal, smooth across gentle curves and sharp where faces meet at more than `crease` degrees.
export function toShaded({ vertices, triangles }, crease = 35) {
  const count = triangles.length / 3, limit = Math.cos(crease * Math.PI / 180);
  const raw = new Float32Array(count * 3), unit = new Float32Array(count * 3);
  const positions = new Float32Array(count * 9), normals = new Float32Array(count * 9);
  const starts = new Uint32Array(vertices.length / 3 + 1);
  for (let t = 0; t < count; t++) {
    const a = triangles[t * 3] * 3, b = triangles[t * 3 + 1] * 3, c = triangles[t * 3 + 2] * 3;
    const ux = vertices[b] - vertices[a], uy = vertices[b + 1] - vertices[a + 1], uz = vertices[b + 2] - vertices[a + 2];
    const vx = vertices[c] - vertices[a], vy = vertices[c + 1] - vertices[a + 1], vz = vertices[c + 2] - vertices[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, length = Math.hypot(nx, ny, nz) || 1;
    raw[t * 3] = nx; raw[t * 3 + 1] = ny; raw[t * 3 + 2] = nz;
    unit[t * 3] = nx / length; unit[t * 3 + 1] = ny / length; unit[t * 3 + 2] = nz / length;
    for (let k = 0; k < 3; k++) starts[triangles[t * 3 + k] + 1]++;
  }
  // Which triangles touch each vertex.
  for (let v = 1; v < starts.length; v++) starts[v] += starts[v - 1];
  const touching = new Uint32Array(count * 3), filled = starts.slice();
  for (let t = 0; t < count; t++) for (let k = 0; k < 3; k++) touching[filled[triangles[t * 3 + k]]++] = t;
  for (let t = 0; t < count; t++) {
    const fx = unit[t * 3], fy = unit[t * 3 + 1], fz = unit[t * 3 + 2];
    for (let k = 0; k < 3; k++) {
      const vertex = triangles[t * 3 + k], at = (t * 3 + k) * 3;
      let x = 0, y = 0, z = 0;
      for (let i = starts[vertex]; i < starts[vertex + 1]; i++) {
        const other = touching[i] * 3;
        if (fx * unit[other] + fy * unit[other + 1] + fz * unit[other + 2] < limit) continue;
        x += raw[other]; y += raw[other + 1]; z += raw[other + 2];
      }
      const length = Math.hypot(x, y, z) || 1;
      positions[at] = vertices[vertex * 3]; positions[at + 1] = vertices[vertex * 3 + 1]; positions[at + 2] = vertices[vertex * 3 + 2];
      normals[at] = x / length; normals[at + 1] = y / length; normals[at + 2] = z / length;
    }
  }
  return { positions, normals };
}

export function toStl({ vertices, triangles }, name = 'Kelus shape') {
  const count = triangles.length / 3;
  const buffer = new ArrayBuffer(84 + count * 50), view = new DataView(buffer);
  const header = String(name).slice(0, 79);
  for (let i = 0; i < header.length; i++) view.setUint8(i, header.charCodeAt(i) & 0x7f);
  view.setUint32(80, count, true);
  let offset = 84;
  for (let t = 0; t < count; t++) {
    const a = triangles[t * 3] * 3, b = triangles[t * 3 + 1] * 3, c = triangles[t * 3 + 2] * 3;
    const ax = vertices[a], ay = vertices[a + 1], az = vertices[a + 2], bx = vertices[b], by = vertices[b + 1], bz = vertices[b + 2], cx = vertices[c], cy = vertices[c + 1], cz = vertices[c + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const length = Math.hypot(nx, ny, nz) || 1;
    nx /= length; ny /= length; nz /= length;
    for (const value of [nx, ny, nz, ax, ay, az, bx, by, bz, cx, cy, cz]) { view.setFloat32(offset, value, true); offset += 4; }
    offset += 2;
  }
  return new Uint8Array(buffer);
}

function linear(hex) {
  return [1, 3, 5].map(i => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
}

// One part's smooth-shaded triangles, welded back into shared corners where position and normal agree.
function weld({ vertices, triangles }, crease) {
  const { positions, normals } = toShaded({ vertices, triangles }, crease);
  const index = new Map(), outP = [], outN = [], indices = new Uint32Array(positions.length / 3);
  for (let i = 0; i < positions.length / 3; i++) {
    const key = `${positions[i * 3].toFixed(4)},${positions[i * 3 + 1].toFixed(4)},${positions[i * 3 + 2].toFixed(4)},` +
      `${normals[i * 3].toFixed(3)},${normals[i * 3 + 1].toFixed(3)},${normals[i * 3 + 2].toFixed(3)}`;
    let at = index.get(key);
    if (at === undefined) {
      at = outP.length / 3;
      index.set(key, at);
      outP.push(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
      outN.push(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]);
    }
    indices[i] = at;
  }
  return { positions: Float32Array.from(outP), normals: Float32Array.from(outN), indices };
}

// glTF 2.0 binary (.glb): one node and mesh per material, PBR metallic-roughness, Y up, metres (the program is Z up, mm).
export function toGlb(result, { name = 'Kani Shape', crease = 35 } = {}) {
  const layers = result.layers?.length ? result.layers
    : [{ name: 'base', material: { ...BASE_MATERIAL }, vertices: result.vertices, triangles: result.triangles }];
  const json = {
    asset: { version: '2.0', generator: 'Kelus Kani Shape' }, scene: 0, scenes: [{ name, nodes: [0] }],
    nodes: [{ name, children: layers.map((_, i) => i + 1) }], meshes: [], materials: [], accessors: [], bufferViews: [], buffers: [],
  };
  const chunks = [];
  let offset = 0;
  const view = (array, target) => {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    json.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.length, target });
    chunks.push(bytes);
    offset += bytes.length;
    const pad = (4 - (offset % 4)) % 4;
    if (pad) { chunks.push(new Uint8Array(pad)); offset += pad; }
    return json.bufferViews.length - 1;
  };
  layers.forEach((layer, i) => {
    const { positions, normals, indices } = weld(layer, crease);
    const count = positions.length / 3;
    const p = new Float32Array(count * 3), q = new Float32Array(count * 3);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < count; v++) {
      const x = positions[v * 3] / 1000, y = positions[v * 3 + 2] / 1000, z = -positions[v * 3 + 1] / 1000;  // Z up mm -> Y up m
      p[v * 3] = x; p[v * 3 + 1] = y; p[v * 3 + 2] = z;
      q[v * 3] = normals[v * 3]; q[v * 3 + 1] = normals[v * 3 + 2]; q[v * 3 + 2] = -normals[v * 3 + 1];
      [x, y, z].forEach((value, k) => { min[k] = Math.min(min[k], value); max[k] = Math.max(max[k], value); });
    }
    json.accessors.push({ bufferView: view(p, 34962), componentType: 5126, count, type: 'VEC3', min, max });
    json.accessors.push({ bufferView: view(q, 34962), componentType: 5126, count, type: 'VEC3' });
    json.accessors.push({ bufferView: view(indices, 34963), componentType: 5125, count: indices.length, type: 'SCALAR' });
    const m = layer.material, alpha = m.alpha ?? 1;
    const material = {
      name: m.name ?? layer.name,
      pbrMetallicRoughness: { baseColorFactor: [...linear(m.color), alpha], metallicFactor: m.metal, roughnessFactor: m.rough },
    };
    if (m.glow) material.emissiveFactor = linear(m.glow);
    if (alpha < 1) material.alphaMode = 'BLEND';
    json.materials.push(material);
    json.meshes.push({ name: layer.name, primitives: [{ attributes: { POSITION: i * 3, NORMAL: i * 3 + 1 }, indices: i * 3 + 2, material: i }] });
    json.nodes.push({ name: layer.name, mesh: i });
  });
  json.buffers.push({ byteLength: offset });
  const text = new TextEncoder().encode(JSON.stringify(json));
  const textLength = text.length + ((4 - (text.length % 4)) % 4);
  const total = 12 + 8 + textLength + 8 + offset;
  const out = new Uint8Array(total), data = new DataView(out.buffer);
  data.setUint32(0, 0x46546c67, true); data.setUint32(4, 2, true); data.setUint32(8, total, true);
  data.setUint32(12, textLength, true); data.setUint32(16, 0x4e4f534a, true);
  out.set(text, 20);
  for (let i = 20 + text.length; i < 20 + textLength; i++) out[i] = 0x20;
  let at = 20 + textLength;
  data.setUint32(at, offset, true); data.setUint32(at + 4, 0x004e4942, true);
  at += 8;
  for (const chunk of chunks) { out.set(chunk, at); at += chunk.length; }
  return out;
}
