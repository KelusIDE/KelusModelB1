// The Kelus bot's slash commands (/playlist, /xp, fun commands, trivia buttons) and the small API the gateway bot on the
// Mac uses for chat XP (discord-bot/). Command logic is shared with discord-bot/src; state lives in D1 (bot_* tables).
import { COMMANDS } from '../../discord-bot/src/commands.mjs';
import { createHandlers } from '../../discord-bot/src/handlers.mjs';
import { fromApi } from '../../discord-bot/src/interactions.mjs';
import { MAX_SONGS } from '../../discord-bot/src/music.mjs';
import { isStaff } from '../../discord-bot/src/permissions.mjs';
import { XP_RULES, levelOf, xpForMessage } from '../../discord-bot/src/xp.mjs';
import { HttpError, digest, snowflake } from './security.js';

export const VERIFY_COMMAND = { name: 'verify', description: 'Verify your Kelus account to unlock the server.', type: 1 };

export class D1Store {
  constructor(db) { this.db = db; }

  async songs(guild) {
    const { results } = await this.db.prepare('SELECT url, title, added_by AS addedBy FROM bot_songs WHERE guild = ? ORDER BY id').bind(guild).all();
    return results;
  }

  async addSongs(guild, entries, by, now = Date.now()) {
    const count = (await this.db.prepare('SELECT COUNT(*) AS n FROM bot_songs WHERE guild = ?').bind(guild).first()).n;
    const room = Math.max(0, MAX_SONGS - count), kept = entries.slice(0, room);
    const result = { added: 0, duplicates: 0, full: entries.length - kept.length };
    if (!kept.length) return result;
    const done = await this.db.batch(kept.map(({ url, title }) =>
      this.db.prepare('INSERT OR IGNORE INTO bot_songs (guild, url, title, added_by, added_at) VALUES (?, ?, ?, ?, ?)').bind(guild, url, title || null, by, now)));
    for (const step of done) if (step.meta?.changes ?? step.changes) result.added++; else result.duplicates++;
    return result;
  }

  async removeSong(guild, number) {
    const song = await this.db.prepare('SELECT id, url, title FROM bot_songs WHERE guild = ? ORDER BY id LIMIT 1 OFFSET ?').bind(guild, number - 1).first();
    if (!song) return null;
    await this.db.prepare('DELETE FROM bot_songs WHERE id = ?').bind(song.id).run();
    return { url: song.url, title: song.title };
  }

  async clearSongs(guild) {
    const done = await this.db.prepare('DELETE FROM bot_songs WHERE guild = ?').bind(guild).run();
    return Number(done.meta?.changes ?? done.changes ?? 0);
  }

  async award(guild, user, amount, now = Date.now(), cooldownMs = XP_RULES.cooldownMs) {
    const found = await this.db.prepare('SELECT xp, last_at AS lastAt FROM bot_xp WHERE guild = ? AND user = ?').bind(guild, user).first();
    const before = found?.xp || 0, awarded = !found || now - found.lastAt >= cooldownMs, after = before + (awarded ? amount : 0);
    await this.db.prepare(`INSERT INTO bot_xp (guild, user, xp, messages, last_at) VALUES (?, ?, ?, 1, ?)
      ON CONFLICT (guild, user) DO UPDATE SET xp = excluded.xp, messages = messages + 1, last_at = excluded.last_at`)
      .bind(guild, user, after, awarded ? now : found.lastAt).run();
    return { awarded, before, after };
  }

  async xp(guild, user) {
    const row = await this.db.prepare('SELECT xp, messages FROM bot_xp WHERE guild = ? AND user = ?').bind(guild, user).first() || { xp: 0, messages: 0 };
    const above = await this.db.prepare('SELECT COUNT(*) AS n FROM bot_xp WHERE guild = ? AND xp > ?').bind(guild, row.xp).first();
    return { xp: row.xp, messages: row.messages, rank: above.n + 1 };
  }

  async top(guild, limit = 10) {
    const { results } = await this.db.prepare('SELECT user, xp, messages FROM bot_xp WHERE guild = ? AND xp > 0 ORDER BY xp DESC, user LIMIT ?')
      .bind(guild, Math.min(25, Math.max(1, limit))).all();
    return results;
  }

  async triviaAnswer(message, user, now = Date.now()) {
    const done = await this.db.prepare('INSERT OR IGNORE INTO bot_trivia (message, user, at) VALUES (?, ?, ?)').bind(message, user, now).run();
    return Number(done.meta?.changes ?? done.changes) === 1;
  }

  triviaWin(message, now = Date.now()) { return this.triviaAnswer(message, '*', now); }

  async forgetTrivia(before) { await this.db.prepare('DELETE FROM bot_trivia WHERE at < ?').bind(before).run(); }
}

const staffRoles = env => (env.STAFF_ROLES || 'Owner,Co-Owner').split(',').map(s => s.trim()).filter(Boolean);

let guildCache = null;  // the server's owner and role names, for 5 minutes (one Discord request per isolate)
async function guildInfo(env, fetcher) {
  if (guildCache?.id === env.DISCORD_GUILD_ID && guildCache.until > Date.now()) return guildCache;
  const response = await fetcher(`https://discord.com/api/v10/guilds/${env.DISCORD_GUILD_ID}`, {
    headers: { Authorization: 'Bot ' + env.DISCORD_BOT_TOKEN }, signal: AbortSignal.timeout(2500),
  });
  if (!response.ok) throw new Error(`Discord server lookup answered ${response.status}`);
  const guild = await response.json();
  guildCache = { id: env.DISCORD_GUILD_ID, ownerId: guild.owner_id, roles: new Map((guild.roles || []).map(role => [role.id, role.name])), until: Date.now() + 300_000 };
  return guildCache;
}

/** A slash command (type 2) or button press (type 3) other than /verify -> the interaction response JSON. */
export async function botInteraction(data, env, fetcher) {
  const { interaction, result } = fromApi(data);
  const handlers = createHandlers({
    store: new D1Store(env.DB), staffRoles: staffRoles(env), log: console,
    async isStaffMember(i) {
      const guild = await guildInfo(env, fetcher);
      const roleNames = (i.member?.roles || []).map(id => guild.roles.get(id)).filter(Boolean);
      return isStaff({ userId: i.user.id, ownerId: guild.ownerId, roleNames }, staffRoles(env));
    },
  });
  if (data.type === 2) await handlers.command(interaction);
  else if (data.type === 3) await handlers.button(interaction);
  return result() || { type: 4, data: { flags: 64, content: 'Something went wrong. Try again in a moment.', allowed_mentions: { parse: [] } } };
}

async function sameSecret(given, expected) {
  if (!given || !expected) return false;
  const [a, b] = await Promise.all([digest(given), digest(expected)]);
  const x = new TextEncoder().encode(a), y = new TextEncoder().encode(b);
  return crypto.subtle.timingSafeEqual ? crypto.subtle.timingSafeEqual(x, y) : a === b;
}

/** /bot/* for the gateway bot: POST award, GET xp, GET top, POST register. Needs `Authorization: Bearer BOT_API_KEY`. */
export async function botApi(request, env, url, fetcher) {
  const key = (request.headers.get('Authorization') || '').replace(/^Bearer\s+/i, '');
  if (!(await sameSecret(key, env.BOT_API_KEY))) throw new HttpError(401, 'Not allowed.');
  const store = new D1Store(env.DB), guild = env.DISCORD_GUILD_ID, json = value => Response.json(value, { headers: { 'Cache-Control': 'no-store' } });
  const route = `${request.method} ${url.pathname}`;
  if (route === 'POST /bot/award') {
    let input;
    try { input = JSON.parse(await request.text()); } catch { throw new HttpError(400, 'Send JSON.'); }
    if (!snowflake(input?.user)) throw new HttpError(400, 'user must be a Discord id.');
    const result = await store.award(guild, input.user, xpForMessage(), Date.now(), XP_RULES.cooldownMs);
    return json({ ...result, level: levelOf(result.after).level });
  }
  if (route === 'GET /bot/xp') {
    const user = url.searchParams.get('user');
    if (!snowflake(user)) throw new HttpError(400, 'user must be a Discord id.');
    return json(await store.xp(guild, user));
  }
  if (route === 'GET /bot/top') return json(await store.top(guild, Number(url.searchParams.get('limit')) || 10));
  if (route === 'POST /bot/register') {
    // One bulk update (one-by-one creation hits Discord's rate limit). Commands of this app that this file does not
    // define are read first and sent back unchanged, so nothing else is removed.
    const path = `https://discord.com/api/v10/applications/${env.DISCORD_CLIENT_ID}/guilds/${guild}/commands`;
    const headers = { Authorization: 'Bot ' + env.DISCORD_BOT_TOKEN, 'Content-Type': 'application/json' };
    const listed = await fetcher(path, { headers, signal: AbortSignal.timeout(10000) });
    if (!listed.ok) throw new HttpError(502, `Discord command list answered ${listed.status}.`);
    const ours = [VERIFY_COMMAND, ...COMMANDS], names = new Set(ours.map(c => c.name));
    const others = (await listed.json()).filter(c => !names.has(c.name))
      .map(({ name, description, options, type, default_member_permissions, nsfw }) => ({ name, description, options, type, default_member_permissions, nsfw }));
    const response = await fetcher(path, { method: 'PUT', headers, body: JSON.stringify([...ours, ...others]), signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw new HttpError(502, `Discord refused the commands (${response.status}).`);
    return json({ registered: ours.map(c => c.name), kept: others.map(c => c.name) });
  }
  throw new HttpError(404, 'Not found.');
}
