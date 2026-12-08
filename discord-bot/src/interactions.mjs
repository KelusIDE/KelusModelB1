// Discord's raw interaction JSON (HTTP interactions, as the Kelus Worker receives them) -> the small object
// handlers.mjs works with; its reply/update -> Discord's interaction response JSON. No Node or discord.js imports, so the
// Worker can bundle it.
const CDN = 'https://cdn.discordapp.com';

export function apiUser(raw) {
  if (!raw?.id) return null;
  return {
    id: raw.id, username: raw.username, globalName: raw.global_name || null, bot: Boolean(raw.bot),
    displayAvatarURL({ size = 256 } = {}) {
      if (!raw.avatar) return `${CDN}/embed/avatars/${Number((BigInt(raw.id) >> 22n) % 6n)}.png`;
      return `${CDN}/avatars/${raw.id}/${raw.avatar}.${raw.avatar.startsWith('a_') ? 'gif' : 'png'}?size=${size}`;
    },
  };
}

/** discord.js-style message options (allowedMentions, poll answers as { text }) -> API message data. */
export function toApiMessage(message) {
  const data = {};
  for (const key of ['content', 'embeds', 'components', 'flags']) if (message[key] !== undefined) data[key] = message[key];
  const mentions = message.allowedMentions;
  data.allowed_mentions = mentions
    ? { parse: mentions.parse || [], ...(mentions.users ? { users: mentions.users } : {}), ...('repliedUser' in mentions ? { replied_user: mentions.repliedUser } : {}) }
    : { parse: [] };  // like the gateway bot's default: nothing pings unless allowed
  if (message.poll) {
    data.poll = {
      question: { text: message.poll.question.text },
      answers: message.poll.answers.map(answer => ({ poll_media: { text: answer.text } })),
      duration: message.poll.duration, allow_multiselect: Boolean(message.poll.allowMultiselect),
    };
  }
  return data;
}

/** -> { interaction, result() } where result() is the interaction response to send back (null before a reply). */
export function fromApi(data) {
  const users = data.data?.resolved?.users || {};
  let options = data.data?.options || [], subcommand = null;
  if (options[0]?.type === 1) {
    subcommand = options[0].name;
    options = options[0].options || [];
  }
  const value = name => options.find(option => option.name === name)?.value ?? null;
  let response = null;
  const interaction = {
    commandName: data.data?.name, customId: data.data?.custom_id, guildId: data.guild_id,
    user: apiUser(data.member?.user || data.user), member: data.member || null,
    message: data.message ? { id: data.message.id, content: data.message.content || '' } : null,
    replied: false, deferred: false,
    options: {
      getSubcommand: () => subcommand,
      getString: name => (value(name) === null ? null : String(value(name))),
      getInteger: name => (value(name) === null ? null : Number(value(name))),
      getBoolean: name => (value(name) === null ? null : Boolean(value(name))),
      getUser: name => apiUser(users[value(name)]),
    },
    async reply(message) {
      interaction.replied = true;
      response = { type: 4, data: toApiMessage(message) };
    },
    async update(message) {
      interaction.replied = true;
      response = { type: 7, data: toApiMessage(message) };
    },
  };
  return { interaction, result: () => response };
}
