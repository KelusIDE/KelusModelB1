import { readFile, writeFile, realpath } from 'node:fs/promises';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline/promises';
import { secret } from './terminal.mjs';
import { discordRequest as discord, normalizeBotToken } from './discord-api.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const path = join(root, 'wrangler.jsonc');
const config = JSON.parse(await readFile(path, 'utf8'));
const cli = await realpath(process.env.WRANGLER_BIN || join(dirname(process.execPath), 'wrangler'));
if (cli.startsWith(root + '/')) throw new Error('Use your globally installed Wrangler, outside this project.');

function command(args, input) {
  return new Promise((done, reject) => {
    const child = spawn(cli, args, { cwd: root, env: { ...process.env, CLOUDFLARE_ACCOUNT_ID: config.account_id, WRANGLER_WRITE_LOGS: 'false', WRANGLER_LOG_SANITIZE: 'true' }, stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '', err = '';
    child.stdout.on('data', value => { out += value; });
    child.stderr.on('data', value => { err += value; });
    child.on('error', reject);
    child.on('exit', code => code === 0 ? done(out) : reject(new Error(`Wrangler ${args[0]} failed. Check your Cloudflare login and Worker configuration.`)));
    child.stdin.end(input || '');
  });
}

async function prompt(text) {
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  try { return (await rl.question(text)).trim(); } finally { rl.close(); }
}

try {
  console.log('Kelus Discord setup. Secrets stay hidden and go directly to Cloudflare.');
  console.log(`Target: ${config.name} · ${config.vars.APP_ORIGIN} · account ${config.account_id}`);
  const version = await command(['--version']);
  if (!version.includes('4.')) throw new Error('Wrangler 4 is required.');
  await command(['secret', 'list', '--config', path, '--name', config.name]);
  console.log('First: copy the TOKEN from Discord Developer Portal → this app → Bot. Other keys are requested later.');
  let botToken = normalizeBotToken(await secret('Discord bot token (hidden): '));
  const application = await discord('/applications/@me', botToken);
  if (application.id !== config.vars.DISCORD_CLIENT_ID) throw new Error('That token belongs to a different Discord app.');
  if (!/^[a-f0-9]{64}$/i.test(application.verify_key || '')) throw new Error('Discord did not return a valid public key.');
  const roles = await discord(`/guilds/${config.vars.DISCORD_GUILD_ID}/roles`, botToken);
  const matches = roles.filter(role => role.name === config.vars.DISCORD_ROLE_NAME);
  if (matches.length !== 1) throw new Error(`Expected exactly one role named ${config.vars.DISCORD_ROLE_NAME}. Rename the correct role or set a unique DISCORD_ROLE_NAME in wrangler.jsonc.`);
  const role = matches[0];
  if (role.managed || role.id === config.vars.DISCORD_GUILD_ID || (BigInt(role.permissions) & (8n | 32n | 268435456n))) throw new Error('The member role must be a normal role without Administrator, Manage Server, or Manage Roles.');
  const bot = application.bot || await discord('/users/@me', botToken);
  const membership = await discord(`/guilds/${config.vars.DISCORD_GUILD_ID}/members/${bot.id}`, botToken);
  const botRoles = roles.filter(r => r.id === config.vars.DISCORD_GUILD_ID || membership.roles.includes(r.id));
  const permissions = botRoles.reduce((bits, r) => bits | BigInt(r.permissions), 0n);
  if (!(permissions & (8n | 268435456n)) || Math.max(...botRoles.map(r => r.position)) <= role.position) throw new Error('Give the bot Manage Roles and move its role above the member role, then run setup again.');
  let clientSecret = await secret('Discord OAuth2 client secret (hidden): ');
  const sitekey = (await prompt(`Turnstile sitekey (public)${config.vars.TURNSTILE_SITEKEY ? ' [Enter to keep saved key]' : ''}: `)) || config.vars.TURNSTILE_SITEKEY;
  let turnstileSecret = await secret('Turnstile secret key (hidden): ');
  if (!clientSecret || !sitekey || !turnstileSecret || /\s/.test(sitekey)) throw new Error('All three credentials are required.');
  if (/^([123])x0/.test(sitekey) || /^([123])x0/.test(turnstileSecret)) throw new Error('Use a real production Turnstile widget, not a testing key.');
  const probe = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body: new URLSearchParams({ secret: turnstileSecret, response: 'XXXX.DUMMY.TOKEN.XXXX' }), signal: AbortSignal.timeout(10000) });
  if (!probe.ok) throw new Error('Turnstile could not validate the secret. Try again later.');
  const result = await probe.json();
  if (result.success !== false || !result['error-codes']?.includes('invalid-input-response') || result['error-codes']?.includes('invalid-input-secret')) throw new Error('The Turnstile secret could not be confirmed. Check the widget keys.');
  const target = ['--config', path, '--name', config.name];
  for (const [name, value] of [['DISCORD_BOT_TOKEN', botToken], ['DISCORD_CLIENT_SECRET', clientSecret], ['TURNSTILE_SECRET', turnstileSecret]]) {
    await command(['secret', 'list', ...target]);
    await command(['secret', 'put', name, ...target], value);
    console.log(`Stored ${name}.`);
  }
  botToken = ''; clientSecret = ''; turnstileSecret = '';
  config.vars.DISCORD_PUBLIC_KEY = application.verify_key;
  config.vars.DISCORD_ROLE_ID = role.id;
  config.vars.TURNSTILE_SITEKEY = sitekey;
  await writeFile(path, JSON.stringify(config, null, 2) + '\n');
  await command(['deploy', '--config', path]);
  console.log(`Deployed ${config.vars.APP_ORIGIN}.`);
  console.log('Now set the Discord Interactions Endpoint URL to ' + config.vars.APP_ORIGIN + '/interactions');
  console.log('Add the OAuth2 redirect URI: ' + config.vars.APP_ORIGIN + '/oauth/discord/callback');
  console.log('Register /verify with: npm run register');
  console.log('Run one real browser verification; then confirm replay rejection before announcing the bot.');
} catch (error) { console.error(error.message); process.exitCode = 1; }
