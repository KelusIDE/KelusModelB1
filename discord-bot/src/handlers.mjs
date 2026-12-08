// What each command does. Works on discord.js interactions and messages, and on the Kelus Worker's HTTP interactions
// (src/interactions.mjs), only through the few methods it calls (reply, update, options.get*). The store may be
// synchronous (src/store.mjs) or asynchronous (D1 in the Worker, src/remote.mjs on the gateway); every call is awaited.
import { HELP } from './commands.mjs';
import { EIGHT_BALL, FACTS, JOKES, RPS_EMOJI, TRIVIA, choose, pick, pollAnswers, rate, roll, rps, ship, shipLine, triviaQuestion } from './fun.mjs';
import { parseLinks, siteName, songText, cleanTitle, MAX_LINKS_PER_RESTOCK, MAX_SONGS } from './music.mjs';
import { isStaff, roleNamesOf } from './permissions.mjs';
import { levelOf, progressBar } from './xp.mjs';

export const EPHEMERAL = 64;  // MessageFlags.Ephemeral: only the person who asked sees the reply
const COLOR = 0x3fa7d6;
const PAGE = 5;  // songs per /playlist show page: each plain link gets Discord's video player under the message
const MEDALS = ['🥇', '🥈', '🥉'];
const NO_PINGS = { parse: [] };

const nameOf = user => user.globalName || user.displayName || user.username || 'Someone';
const avatarOf = user => (typeof user.displayAvatarURL === 'function' ? user.displayAvatarURL({ size: 256 }) : undefined);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export async function xpCard(store, guildId, user) {
  const { xp, messages, rank } = await store.xp(guildId, user.id);
  const { level, into, needed } = levelOf(xp);
  const avatar = avatarOf(user);
  return {
    title: `⭐ ${nameOf(user)}`,
    color: COLOR,
    ...(avatar ? { thumbnail: { url: avatar } } : {}),
    description: `${progressBar(into, needed)}  ${into} / ${needed} XP to level ${level + 1}`,
    fields: [
      { name: 'Level', value: String(level), inline: true },
      { name: 'XP', value: String(xp), inline: true },
      { name: 'Rank', value: `#${rank}`, inline: true },
      { name: 'Messages', value: String(messages), inline: true },
    ],
  };
}

export async function leaderboardCard(store, guildId) {
  const rows = await store.top(guildId, 10);
  const lines = rows.map((row, i) => `${MEDALS[i] || `**${i + 1}.**`} <@${row.user}> · level ${levelOf(row.xp).level} · ${row.xp} XP`);
  return { title: '🏆 XP leaderboard', color: COLOR, description: lines.join('\n') || 'Nobody has XP yet. Start chatting!' };
}

/**
 * isStaffMember(interaction) -> boolean (or a promise of one): may this person change the playlist? The default reads
 * the discord.js guild and member; the Worker passes one that asks Discord for the server's owner and role names.
 */
export function createHandlers({ store, staffRoles, isStaffMember, random = Math.random, now = Date.now, log = console }) {
  const staff = isStaffMember || (interaction => isStaff({
    userId: interaction.user.id, ownerId: interaction.guild?.ownerId, roleNames: roleNamesOf(interaction.member, interaction.guild),
  }, staffRoles));

  async function playlist(interaction) {
    const guild = interaction.guildId, options = interaction.options, sub = options.getSubcommand();
    if (['restock', 'remove', 'clear'].includes(sub) && !(await staff(interaction))) {
      return interaction.reply({ content: '🔒 Only the owner and co-owners can change the playlist.', flags: EPHEMERAL });
    }
    if (sub === 'show' || sub === 'random' || sub === 'play') {
      // Plain links in the message text (not inside an embed), so Discord shows its YouTube/Spotify/SoundCloud player.
      const songs = await store.songs(guild);
      if (!songs.length) {
        return interaction.reply({ content: '🎵 The playlist is empty. The owner or a co-owner can add songs with `/playlist restock`.', flags: EPHEMERAL });
      }
      if (sub === 'random' || sub === 'play') {
        const number = sub === 'random' ? Math.floor(random() * songs.length) : options.getInteger('number') - 1;
        if (!songs[number]) return interaction.reply({ content: `There is no song #${number + 1}: the playlist has ${plural(songs.length, 'song')}.`, flags: EPHEMERAL });
        const label = sub === 'random' ? '🎲 Random pick' : '🎶 Now sharing';
        return interaction.reply({ content: `${label}: ${songText(songs[number], number + 1)}`, allowedMentions: NO_PINGS });
      }
      const pages = Math.ceil(songs.length / PAGE), page = Math.min(options.getInteger('page') || 1, pages);
      const first = (page - 1) * PAGE;
      const lines = songs.slice(first, first + PAGE).map((song, i) => songText(song, first + i + 1));
      const more = pages > 1 ? ` · \`/playlist show page:${page < pages ? page + 1 : 1}\` for ${page < pages ? 'more' : 'the start'}` : '';
      return interaction.reply({
        content: `🎵 **Server playlist** · page ${page} of ${pages} · ${plural(songs.length, 'song')}${more}\n\n${lines.join('\n')}`,
        allowedMentions: NO_PINGS,
      });
    }
    if (sub === 'restock') {
      const { links, rejected, extra } = parseLinks(options.getString('links'), options.getString('title'));
      if (!links.length) return interaction.reply({ content: '⚠️ No links found. Paste full links like `https://youtu.be/...`, separated by spaces.', flags: EPHEMERAL });
      const result = await store.addSongs(guild, links, interaction.user.id, now());
      const notes = [`✅ Playlist restocked: ${plural(result.added, 'new song')}.`];
      if (result.duplicates) notes.push(`${plural(result.duplicates, 'link')} already in the playlist.`);
      if (result.full) notes.push(`${plural(result.full, 'link')} left out: the playlist holds ${MAX_SONGS} songs.`);
      if (extra) notes.push(`${plural(extra, 'link')} left out: up to ${MAX_LINKS_PER_RESTOCK} at a time.`);
      if (rejected.length) notes.push(`Not links, skipped: ${rejected.slice(0, 5).map(r => `\`${r.slice(0, 40).replace(/`/g, '')}\``).join(', ')}`);
      return interaction.reply({ content: notes.join('\n'), allowedMentions: NO_PINGS });
    }
    if (sub === 'remove') {
      const song = await store.removeSong(guild, options.getInteger('number'));
      return song
        ? interaction.reply({ content: `🗑️ Removed **${cleanTitle(song.title) || siteName(song.url)}**.`, allowedMentions: NO_PINGS })
        : interaction.reply({ content: 'There is no song with that number. Check `/playlist show`.', flags: EPHEMERAL });
    }
    if (sub === 'clear') {
      if (!options.getBoolean('confirm')) return interaction.reply({ content: 'Nothing removed. Set `confirm` to True to empty the playlist.', flags: EPHEMERAL });
      return interaction.reply({ content: `🧹 Playlist emptied (${plural(await store.clearSongs(guild), 'song')} removed).` });
    }
    return interaction.reply({ content: 'Unknown playlist command.', flags: EPHEMERAL });
  }

  const commands = {
    playlist,
    xp: async i => i.reply({ embeds: [await xpCard(store, i.guildId, i.options.getUser('member') || i.user)] }),
    leaderboard: async i => i.reply({ embeds: [await leaderboardCard(store, i.guildId)] }),
    '8ball': i => i.reply({ content: `🎱 **${i.options.getString('question')}**\n${pick(EIGHT_BALL, random)}`, allowedMentions: NO_PINGS }),
    coinflip: i => i.reply({ content: random() < 0.5 ? '🪙 **Heads!**' : '🪙 **Tails!**' }),
    roll(i) {
      const result = roll(i.options.getString('dice') || '1d6', random);
      if (result.error) return i.reply({ content: `🎲 ${result.error}`, flags: EPHEMERAL });
      const bonus = result.modifier ? ` ${result.modifier > 0 ? '+' : '-'} ${Math.abs(result.modifier)}` : '';
      const shown = result.count > 1 || bonus ? `[${result.rolls.join(', ')}]${bonus} = ` : '';
      return i.reply({ content: `🎲 ${result.count}d${result.sides}: ${shown}**${result.total}**` });
    },
    rps(i) {
      const choice = i.options.getString('choice'), { bot, result } = rps(choice, random);
      const verdict = { win: 'You win! 🎉', lose: 'I win! 😎', tie: "It's a tie! 🤝" }[result];
      return i.reply({ content: `${RPS_EMOJI[choice]} vs ${RPS_EMOJI[bot]}: ${verdict}` });
    },
    choose(i) {
      const result = choose(i.options.getString('options'), random);
      return result
        ? i.reply({ content: `🤔 I pick **${result.choice}**.`, allowedMentions: NO_PINGS })
        : i.reply({ content: 'Give me at least two things, separated by commas.', flags: EPHEMERAL });
    },
    ship(i) {
      const first = i.options.getUser('first'), second = i.options.getUser('second') || i.user;
      const score = ship(first.id, second.id), hearts = Math.round(score / 10);
      return i.reply({ content: `💘 <@${first.id}> + <@${second.id}> = **${score}%**\n${'❤️'.repeat(hearts)}${'🖤'.repeat(10 - hearts)}\n${shipLine(score)}`, allowedMentions: NO_PINGS });
    },
    rate: i => i.reply({ content: `⭐ I rate **${i.options.getString('thing')}** a **${rate(i.options.getString('thing'))}/10**.`, allowedMentions: NO_PINGS }),
    joke: i => i.reply({ content: `😂 ${pick(JOKES, random)}` }),
    fact: i => i.reply({ content: `🧠 ${pick(FACTS, random)}` }),
    trivia(i) {
      const { number, question, answers } = triviaQuestion(random);
      return i.reply({
        content: `🧠 **${question}**`,
        components: [{ type: 1, components: answers.map(a => ({ type: 2, style: 2, label: a.text, custom_id: `trivia:${number}:${a.index}` })) }],
      });
    },
    hug: i => action(i, '🤗', 'hugs', 'gives themselves a big hug'),
    highfive: i => action(i, '🙌', 'high-fives', 'high-fives the air'),
    poll(i) {
      const answers = pollAnswers(i.options.getString('answers'));
      if (!answers) return i.reply({ content: 'Give 2 to 10 different answers, separated by commas.', flags: EPHEMERAL });
      return i.reply({ poll: { question: { text: i.options.getString('question') }, answers: answers.map(text => ({ text })),
        duration: i.options.getInteger('hours') || 24, allowMultiselect: false } });
    },
    avatar(i) {
      const user = i.options.getUser('member') || i.user;
      return i.reply({ embeds: [{ title: `🖼️ ${nameOf(user)}`, color: COLOR, image: { url: typeof user.displayAvatarURL === 'function' ? user.displayAvatarURL({ size: 512 }) : '' } }] });
    },
    help: i => i.reply({ embeds: [{ title: '🦦 What I can do', color: COLOR, description: HELP }], flags: EPHEMERAL }),
  };

  function action(i, emoji, verb, alone) {
    const target = i.options.getUser('member');
    if (target.id === i.user.id) return i.reply({ content: `${emoji} <@${i.user.id}> ${alone}.`, allowedMentions: NO_PINGS });
    return i.reply({ content: `${emoji} <@${i.user.id}> ${verb} <@${target.id}>!`, allowedMentions: { users: [target.id] } });
  }

  async function command(interaction) {
    const run = commands[interaction.commandName];
    if (!run) return interaction.reply({ content: 'I do not know that command (yet).', flags: EPHEMERAL });
    try {
      await run(interaction);
    } catch (error) {
      log.error(`/${interaction.commandName} failed:`, error?.message || error);
      if (!interaction.replied && !interaction.deferred) {
        await interaction.reply({ content: 'Something went wrong. Try again in a moment.', flags: EPHEMERAL }).catch(() => {});
      }
    }
  }

  async function button(interaction) {
    const [kind, number, index] = String(interaction.customId).split(':');
    if (kind !== 'trivia') return;
    const question = TRIVIA[Number(number)], key = interaction.message.id, user = interaction.user.id;
    if (!question) return interaction.reply({ content: 'This question has expired.', flags: EPHEMERAL });
    const late = 'Someone already got this one. Try `/trivia` for a new question!';
    if (String(interaction.message.content || '').includes('got it first')) return interaction.reply({ content: late, flags: EPHEMERAL });
    if (!(await store.triviaAnswer(key, user, now()))) return interaction.reply({ content: 'You already answered this one.', flags: EPHEMERAL });
    if (Number(index) !== 0) return interaction.reply({ content: '❌ Not quite! Someone else can still get it.', flags: EPHEMERAL });
    if (!(await store.triviaWin(key, now()))) return interaction.reply({ content: late, flags: EPHEMERAL });
    return interaction.update({ content: `🧠 **${question[0]}**\n🏆 <@${user}> got it first: **${question[1]}**`, components: [], allowedMentions: NO_PINGS });
  }

  /** `!xp`, `!top`, `!help` in chat. Returns true when the message was one of them. */
  async function prefixCommand(message, prefix = '!') {
    if (!message.content.startsWith(prefix)) return false;
    const word = message.content.slice(prefix.length).trim().split(/\s+/)[0]?.toLowerCase();
    const quiet = { repliedUser: false, parse: [] };
    if (['xp', 'rank', 'level'].includes(word)) {
      const target = message.mentions?.users?.first?.() || message.author;
      await message.reply({ embeds: [await xpCard(store, message.guildId, target)], allowedMentions: quiet });
      return true;
    }
    if (['top', 'leaderboard', 'lb'].includes(word)) {
      await message.reply({ embeds: [await leaderboardCard(store, message.guildId)], allowedMentions: quiet });
      return true;
    }
    if (word === 'help') {
      await message.reply({ embeds: [{ title: '🦦 What I can do', color: COLOR, description: HELP }], allowedMentions: quiet });
      return true;
    }
    return false;
  }

  return { command, button, prefixCommand, commands };
}
