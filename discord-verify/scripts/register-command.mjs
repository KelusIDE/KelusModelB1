import { readFile } from 'node:fs/promises';
import { normalizeBotToken } from './discord-api.mjs';
import { secret } from './terminal.mjs';

try {
  const config = JSON.parse(await readFile(new URL('../wrangler.jsonc', import.meta.url), 'utf8'));
  const token = normalizeBotToken(process.env.DISCORD_BOT_TOKEN || await secret('Discord bot token (hidden): '));
  const response = await fetch(`https://discord.com/api/v10/applications/${config.vars.DISCORD_CLIENT_ID}/guilds/${config.vars.DISCORD_GUILD_ID}/commands`, {
    method: 'POST', headers: { Authorization: 'Bot ' + token, 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: 'verify', description: 'Verify your Kelus account to unlock the server.', type: 1 }), signal: AbortSignal.timeout(10000)
  });
  if (!response.ok) { console.error('Discord command registration failed (' + response.status + '). Check the app, server and bot token.'); process.exitCode = 1; }
  else console.log('Registered /verify in the Kelus server. Existing unrelated commands were preserved.');
} catch (error) { console.error(error.message); process.exitCode = 1; }
