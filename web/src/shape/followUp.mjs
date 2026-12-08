// A change of size needs no model: the program is already written, so one more line resizes it exactly.
const SIZE_WORDS = new Set(`make it that this can could would you please pls now ok okay a an bit little lot much more bigger larger smaller
  taller shorter times mm cm tall high height to the size change scale up down shrink enlarge i want maybe x wide long`.split(/\s+/));

/** True when a message only asks for a different size, so it refers to the object before it. */
export function asksForSize(text) {
  const words = text.toLowerCase().match(/[a-z]+|\d+(?:\.\d+)?/g) ?? [];
  const real = words.filter(word => !/^\d/.test(word));
  return real.length > 0 && real.every(word => SIZE_WORDS.has(word));
}

function sizeLine(text) {
  const lower = text.toLowerCase();
  const slight = /\b(bit|little)\b/.test(lower);
  const times = /(\d+(?:\.\d+)?)\s*(?:x|times)\b/.exec(lower);
  const shrinks = /\b(smaller|shorter|shrink)\b|scale (?:it |this |that )?down/.test(lower);
  if (times && Number(times[1]) > 0) return `scale ${shrinks ? +(1 / Number(times[1])).toFixed(3) : Number(times[1])}`;
  if (shrinks) return `scale ${slight ? 0.85 : 0.7}`;
  if (/\b(bigger|larger|taller|enlarge)\b|scale (?:it |this |that )?up/.test(lower)) return `scale ${slight ? 1.2 : 1.5}`;
  const size = /(\d+(?:\.\d+)?)\s*(mm|cm)?/.exec(lower);
  if (!size || !(Number(size[1]) > 0)) return null;
  const millimetres = Number(size[1]) * (size[2] === 'cm' ? 10 : 1);
  return `fit ${/\b(wide|long)\b/.test(lower) ? 'xy' : 'z'} ${millimetres}`;
}

/** The new reply when the latest message only resizes the object in the reply before it, otherwise null. */
export function resizedShape(turns) {
  const ask = turns[turns.length - 1], before = turns[turns.length - 2];
  if (ask?.role !== 'user' || before?.role !== 'assistant' || !asksForSize(ask.content)) return null;
  const program = /```[ \t]*shape[^\n]*\n([\s\S]*?)```/.exec(before.content)?.[1];
  const line = program && sizeLine(ask.content);
  return line ? '```shape\n' + program.trimEnd() + '\n' + line + '\n```' : null;
}
