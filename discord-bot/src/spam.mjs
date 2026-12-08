// Spam check: the same (or nearly the same) message again and again, or one word over and over in one message.
// A hit means a one-minute timeout (src/bot.mjs). Owners, co-owners and moderators are never checked.

export const SPAM_RULES = {
  windowMs: 30_000,   // messages older than this are forgotten
  repeats: 3,         // this many similar messages inside the window is spam
  similarity: 0.8,    // letter-pair overlap (0..1) at which two messages count as "the same kind of words"
  floodWords: 8,      // one word at least this many times in one message...
  floodShare: 0.7,    // ...and at least this share of its words is spam too
  timeoutMs: 60_000,  // the timeout
};

/** Lower case, accents and stretched letters ("heyyyyy") folded, links/mentions/custom emoji reduced to a word. */
export function normalize(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/<a?:(\w+):\d+>/g, ' $1 ')
    .replace(/<(?:@[!&]?|#)\d+>/g, ' @ ')
    .replace(/https?:\/\/\S+/g, ' link ')
    .normalize('NFKD').replace(/[̀-ͯ]/g, '')
    .replace(/(.)\1{2,}/gu, '$1$1')
    .replace(/[^\p{L}\p{N}\p{Extended_Pictographic}@ ]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function pairs(text) {
  const letters = Array.from(text.replace(/ /g, '')), counts = new Map();
  for (let i = 0; i + 1 < letters.length; i++) {
    const pair = letters[i] + letters[i + 1];
    counts.set(pair, (counts.get(pair) || 0) + 1);
  }
  return counts;
}

/** Dice coefficient over letter pairs of two normalized texts: 1 = the same, 0 = nothing shared. */
export function similarity(a, b) {
  if (a === b) return 1;
  const x = pairs(a), y = pairs(b);
  let shared = 0, total = 0;
  for (const [pair, n] of x) {
    shared += Math.min(n, y.get(pair) || 0);
    total += n;
  }
  for (const n of y.values()) total += n;
  return total ? (2 * shared) / total : 0;
}

/** One word repeated to fill a message ("lol lol lol lol lol lol lol lol"). */
export function wordFlood(clean, rules = SPAM_RULES) {
  const words = clean.split(' ').filter(Boolean);
  if (words.length < rules.floodWords) return false;
  const counts = new Map();
  for (const word of words) counts.set(word, (counts.get(word) || 0) + 1);
  const top = Math.max(...counts.values());
  return top >= rules.floodWords && top / words.length >= rules.floodShare;
}

export class SpamGuard {
  constructor(rules = {}) {
    this.rules = { ...SPAM_RULES, ...rules };
    this.recent = new Map();  // person key -> [{ id, clean, at }]
  }

  /**
   * One message from one person (key, e.g. "guild:user"). Returns { spam: false } or
   * { spam: true, reason, messageIds } with the similar messages to delete.
   */
  check(key, id, text, now = Date.now()) {
    const rules = this.rules, clean = normalize(text);
    const list = (this.recent.get(key) || []).filter(m => now - m.at <= rules.windowMs);
    if (!clean) {  // a picture or sticker alone
      if (list.length) this.recent.set(key, list); else this.recent.delete(key);
      return { spam: false };
    }
    if (wordFlood(clean, rules)) {
      this.recent.delete(key);
      return { spam: true, reason: 'the same word over and over', messageIds: [id] };
    }
    const similar = list.filter(m => similarity(m.clean, clean) >= rules.similarity);
    if (similar.length + 1 >= rules.repeats) {
      this.recent.delete(key);
      return { spam: true, reason: 'the same message again and again', messageIds: [...similar.map(m => m.id), id] };
    }
    list.push({ id, clean, at: now });
    if (list.length > 20) list.shift();
    this.recent.set(key, list);
    return { spam: false };
  }

  /** Forget people who have been quiet for a whole window (call now and then). */
  sweep(now = Date.now()) {
    for (const [key, list] of this.recent) if (!list.some(m => now - m.at <= this.rules.windowMs)) this.recent.delete(key);
  }
}
