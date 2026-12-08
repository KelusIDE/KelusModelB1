// Kani Shape 1 saw only 49 different words on its tags, so an unknown name comes back as a known one ("Jordan" became JACK).
// The text objects are fixed formulas of their word (data/shape_families.py), so when a request names its word, the site writes
// the program for that word itself: the same lines training would have taught, with the tag as long as the word needs.

// Python's n(): whole or one decimal, half steps from 10 mm up, ties to even like Python's round().
function roundEven(x) {
  const floor = Math.floor(x), part = x - floor;
  if (Math.abs(part - 0.5) > 1e-9) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
}
function n(x) {
  let v = Math.abs(x) >= 10 ? roundEven(x * 2) / 2 : roundEven(x * 10) / 10;
  if (Object.is(v, -0) || v === 0) return '0';
  return String(v);
}
const nums = (...values) => values.map(n).join(' ');

const FAMILIES = {
  keychain(word) {
    const size = 10, d = size * 2.2, t = 3, w = Math.max(word.length * size * 0.9 + 18, 36);
    return ['# tag', `add box ${nums(w, d, t)} edge=${n(d * 0.3)}`, '# ring hole', `cut cyl ${nums(2.5, t + 2)} at ${nums(-w / 2 + 6, 0, -1)}`,
      '# text', `add text "${word}" ${nums(size, 1.5)} at ${nums(4, 0, t - 0.2)}`];
  },
  nameplate(word) {
    const size = 14, w = Math.max(word.length * size * 0.9 + 16, 50);
    return ['# plate', `add box ${nums(w, 6, size * 2.2)} edge=1.5 at 0 0 3`, '# foot', `add box ${nums(w, 26, 4)} edge=2`,
      '# text', `add text "${word}" ${nums(size, 1.5)} rot 90 0 0 at ${nums(0, -2.7, size * 1.1 + 3)}`];
  },
  stamp(word) {
    const size = 12, w = Math.max(word.length * size * 0.9 + 8, 30);
    return ['# handle', 'add lathe 8,8 5,18 6,30 9,38 0,44 at 0 0 0', '# block', `add box ${nums(w, size * 1.6, 9)} edge=2`,
      '# raised text', `add text "${word}" ${nums(size, 2)} rot 180 0 0 at 0 0 0.5`];
  },
  'plant label'(word) {
    const size = 9, w = Math.max(word.length * size * 0.9 + 12, 40);
    return ['# head', `add box ${nums(w, size * 2, 2.5)} edge=2 at 0 45 0`, '# stake', 'add shape -5,36 5,36 0,-30 2.5',
      '# text', `add text "${word}" ${nums(size, 1)} at 0 45 2.3`];
  },
};

// Words that point at a name without being one ("with my name").
const NOT_NAMES = new Set('a an the my me your his her their our its it this that name word text something anything one'.split(' '));
const SAID = /\b(?:that|which)?\s*(?:says|say|saying|reads|reading|spelling|named|called|labell?ed|engraved(?: with)?|printed with|with the (?:name|word|text)|with (?:name|text))\s+([\p{L}\p{N}][\p{L}\p{N}&+!.-]*)/iu;

/** The word a request asks to put on a tag, in capitals like training, or null when it names none the font can draw. */
export function askedWord(request) {
  const quoted = /"([^"\n]{1,14})"|“([^”\n]{1,14})”/.exec(request);
  const raw = quoted ? (quoted[1] ?? quoted[2]) : (SAID.exec(request)?.[1] ?? /\bwith\s+([\p{L}\p{N}][\p{L}\p{N}&+!.-]*)\s+on\s+it\b/iu.exec(request)?.[1]);
  if (!raw) return null;
  const word = (quoted ? raw.trim() : raw.replace(/[.!]+$/, '')).toUpperCase();
  if (!word || word.length > 14 || (!quoted && NOT_NAMES.has(word.toLowerCase())) || !/^[A-Z0-9][A-Z0-9 &+!.-]*$/.test(word)) return null;
  return word;
}

/** The reply with its text object rewritten for the word the request asked for; any other reply comes back unchanged. */
export function withAskedWord(reply, request) {
  const block = /```[ \t]*shape[^\n]*\n([\s\S]*?)```/.exec(reply);
  const word = block && askedWord(request);
  if (!word) return reply;
  const lines = block[1].trimEnd().split('\n');
  const kind = lines[0]?.replace(/^#\s*/, '').trim();
  const family = FAMILIES[kind];
  if (!family || !lines.some(line => /^add text "/.test(line))) return reply;
  // Whole-object lines the model added after the object ("fit xy 80", "scale 1.5") still apply.
  const after = lines.filter(line => /^(fit|scale)\b/.test(line));
  const program = [`# ${kind}`, ...family(word), ...after].join('\n');
  return reply.slice(0, block.index) + '```shape\n' + program + '\n```' + reply.slice(block.index + block[0].length);
}
