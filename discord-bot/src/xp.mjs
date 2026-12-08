// Chat XP: 15-25 XP for a message, at most once a minute per person; level n -> n + 1 costs 5n² + 50n + 100 XP.

export const XP_RULES = { min: 15, max: 25, cooldownMs: 60_000 };

export const levelCost = level => 5 * level ** 2 + 50 * level + 100;

/** Total XP -> { level, into (XP into this level), needed (XP this level takes) }. */
export function levelOf(total) {
  let level = 0, left = Math.max(0, Math.floor(total));
  while (left >= levelCost(level)) {
    left -= levelCost(level);
    level++;
  }
  return { level, into: left, needed: levelCost(level) };
}

export function progressBar(into, needed, width = 12) {
  const filled = Math.max(0, Math.min(width, Math.round((into / needed) * width)));
  return '█'.repeat(filled) + '░'.repeat(width - filled);
}

export const xpForMessage = (random = Math.random) => XP_RULES.min + Math.floor(random() * (XP_RULES.max - XP_RULES.min + 1));
