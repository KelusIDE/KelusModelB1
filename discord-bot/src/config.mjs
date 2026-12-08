import { fileURLToPath } from 'node:url';

export const KELUS_GUILD = '1554631820560044164';

/** Settings from the environment. The token is required; everything else has a default. */
export function loadConfig(env = process.env) {
  const token = (env.DISCORD_BOT_TOKEN || '').trim();
  if (!token) throw new Error('DISCORD_BOT_TOKEN is not set. Save it once with `npm run token`, then start the bot with `npm run up`.');
  return {
    token,
    guildId: env.DISCORD_GUILD_ID ?? KELUS_GUILD,  // an empty value lets the bot work in every server it is in
    staffRoles: (env.STAFF_ROLES || 'Owner,Co-Owner').split(',').map(s => s.trim()).filter(Boolean),
    prefix: env.BOT_PREFIX || '!',
    dataPath: env.BOT_DATA || fileURLToPath(new URL('../data/bot.sqlite', import.meta.url)),
    workerUrl: env.KELUS_WORKER_URL || 'https://discord.kelus.org',
    botApiKey: (env.BOT_API_KEY || '').trim(),  // set: XP lives in the Kelus Worker; empty: in dataPath
  };
}
