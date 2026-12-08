// Asks the Kelus Worker to add or update the Kelus bot's slash commands (/verify, /playlist, /xp, fun) in the Kelus
// server with the bot token it already holds; each command is created by name, so nothing else is removed. Then prints
// the invite link that gives the Kelus bot the extra permissions the spam guard needs.
import { PermissionFlagsBits } from 'discord.js';

const key = (process.env.BOT_API_KEY || '').trim();
const base = (process.env.KELUS_WORKER_URL || 'https://discord.kelus.org').replace(/\/$/, '');
const CLIENT_ID = '1568489573259153468', GUILD = '1554631820560044164';
if (!key) {
  console.error('No Worker key: run `npm run link` first.');
  process.exit(1);
}
const response = await fetch(base + '/bot/register', { method: 'POST', headers: { Authorization: 'Bearer ' + key }, signal: AbortSignal.timeout(60000) });
const answer = await response.json().catch(() => ({}));
if (!response.ok) {
  console.error(`Registration failed (${response.status}): ${answer.error || 'no details'}`);
  process.exit(1);
}
console.log(`Registered: ${answer.registered.map(name => '/' + name).join(' ')}`);
const permissions = [
  PermissionFlagsBits.ManageRoles, PermissionFlagsBits.ViewChannel, PermissionFlagsBits.SendMessages, PermissionFlagsBits.EmbedLinks,
  PermissionFlagsBits.ReadMessageHistory, PermissionFlagsBits.ManageMessages, PermissionFlagsBits.ModerateMembers,
].reduce((all, bit) => all | bit, 0n);
console.log(`\nGive the Kelus bot the spam guard's permissions (open once, keep the server, Authorize):\n` +
  `https://discord.com/oauth2/authorize?client_id=${CLIENT_ID}&scope=bot%20applications.commands&permissions=${permissions}` +
  `&guild_id=${GUILD}&disable_guild_select=true`);
