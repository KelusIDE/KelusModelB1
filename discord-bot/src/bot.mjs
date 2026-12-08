// The Kelus bot's chat side: the spam guard (1-minute timeouts), chat XP and !xp / !top / !help. It keeps a gateway
// connection open with the Kelus bot token, so it needs the Message Content intent and a machine that stays on.
// Slash commands (/playlist, /xp, fun) are answered by the Kelus Worker (discord-verify/src/bot.js), which also keeps
// the XP: this process reports messages to it with BOT_API_KEY. Without BOT_API_KEY it runs alone on data/bot.sqlite
// and answers slash commands itself (an app with no Interactions Endpoint URL).
import { Client, Events, GatewayIntentBits, PermissionFlagsBits } from 'discord.js';
import { loadConfig } from './config.mjs';
import { createHandlers } from './handlers.mjs';
import { isStaff, roleNamesOf } from './permissions.mjs';
import { SPAM_RULES, SpamGuard } from './spam.mjs';
import { RemoteStore } from './remote.mjs';
import { Store } from './store.mjs';
import { XP_RULES, levelOf, xpForMessage } from './xp.mjs';

const log = (...parts) => console.log(new Date().toISOString(), ...parts);
let config;
try {
  config = loadConfig();
} catch (error) {
  console.error(error.message);
  process.exit(1);
}
const remote = Boolean(config.botApiKey);
const store = remote ? new RemoteStore(config.workerUrl, config.botApiKey) : new Store(config.dataPath);
const guard = new SpamGuard();
const handlers = createHandlers({ store, staffRoles: config.staffRoles, log: { error: log } });
const client = new Client({
  intents: [GatewayIntentBits.Guilds, GatewayIntentBits.GuildMessages, GatewayIntentBits.MessageContent],
  allowedMentions: { parse: [] },  // nothing the bot says pings anyone unless a reply allows it
});
const ours = guildId => !config.guildId || guildId === config.guildId;

async function punish(message, verdict) {
  const member = message.member, person = message.author.id;
  let timedOut = false;
  if (member?.moderatable) {
    try {
      await member.timeout(SPAM_RULES.timeoutMs, `Spam: ${verdict.reason}`);
      timedOut = true;
    } catch (error) {
      log('timeout failed:', error?.message || error);
    }
  }
  await Promise.all(verdict.messageIds.map(id => message.channel.messages.delete(id).catch(() => {})));
  const note = await message.channel.send({
    content: timedOut ? `🔇 <@${person}> is timed out for 1 minute: ${verdict.reason}.` : `⚠️ <@${person}>, please stop spamming (${verdict.reason}).`,
    allowedMentions: { users: [person] },
  }).catch(() => null);
  if (note) setTimeout(() => note.delete().catch(() => {}), 20_000).unref();
  log(`spam from ${person}: ${timedOut ? 'timed out' : 'warned (cannot time out)'}: ${verdict.reason}`);
}

client.once(Events.ClientReady, ready => log(`online as ${ready.user.tag} in ${ready.guilds.cache.size} server(s); XP ${remote ? 'kept by ' + config.workerUrl : 'kept in ' + config.dataPath}`));

client.on(Events.MessageCreate, async message => {
  try {
    if (!message.inGuild() || message.author.bot || message.webhookId || message.system || !ours(message.guildId)) return;
    const member = message.member;
    const exempt = isStaff({ userId: message.author.id, ownerId: message.guild.ownerId, roleNames: roleNamesOf(member) }, config.staffRoles)
      || Boolean(member?.permissions?.has(PermissionFlagsBits.ManageMessages));
    if (!exempt) {
      const verdict = guard.check(`${message.guildId}:${message.author.id}`, message.id, message.content);
      if (verdict.spam) return await punish(message, verdict);
    }
    if (await handlers.prefixCommand(message, config.prefix)) return;
    const { awarded, before, after } = await store.award(message.guildId, message.author.id, xpForMessage(), Date.now(), XP_RULES.cooldownMs);
    const level = levelOf(after).level;
    if (awarded && level > levelOf(before).level) {
      await message.channel.send({ content: `🎉 <@${message.author.id}> reached **level ${level}**!` });
    }
  } catch (error) {
    log('message failed:', error?.message || error);
  }
});

client.on(Events.InteractionCreate, async interaction => {
  if (remote || !interaction.inGuild() || !ours(interaction.guildId)) return;  // the Worker answers these
  try {
    if (interaction.isChatInputCommand()) await handlers.command(interaction);
    else if (interaction.isButton()) await handlers.button(interaction);
  } catch (error) {
    log('interaction failed:', error?.message || error);
  }
});

client.on(Events.Error, error => log('client error:', error?.message || error));
setInterval(() => guard.sweep(), 60_000).unref();

let stopping = false;
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, async () => {
    if (stopping) return;
    stopping = true;
    log(`stopping (${signal})`);
    await client.destroy().catch(() => {});
    store.close?.();
    process.exit(0);
  });
}

client.login(config.token).catch(error => {
  log('login failed:', error?.code === 'TokenInvalid' ? 'the bot token was rejected (run `npm run token` again)' : error?.message || error);
  if (/disallowed intents/i.test(String(error?.message))) log('turn on "Message Content Intent" on the Developer Portal Bot page');
  process.exit(1);
});
