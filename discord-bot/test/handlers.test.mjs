import test from 'node:test';
import assert from 'node:assert/strict';
import { createHandlers, EPHEMERAL } from '../src/handlers.mjs';
import { Store } from '../src/store.mjs';

const OWNER = '100', COOWNER = '200', MEMBER = '300';
const roleNames = { [OWNER]: [], [COOWNER]: ['Co-Owner'], [MEMBER]: ['Member'] };

function interaction(commandName, userId, values = {}, subcommand) {
  const replies = [];
  return {
    commandName, guildId: 'g', replies,
    user: { id: userId, username: `user${userId}` },
    guild: { ownerId: OWNER },
    member: { roles: { cache: roleNames[userId].map(name => ({ name })) } },
    options: {
      getSubcommand: () => subcommand,
      getString: name => values[name] ?? null,
      getInteger: name => values[name] ?? null,
      getBoolean: name => values[name] ?? null,
      getUser: name => values[name] ?? null,
    },
    reply: async message => { replies.push(message); },
  };
}

const setup = () => {
  const store = new Store(':memory:');
  return { store, handlers: createHandlers({ store, random: () => 0, now: () => 1, log: { error() {} } }) };
};

test('only the owner and co-owners can restock, remove or clear the playlist', async () => {
  const { store, handlers } = setup();
  const denied = interaction('playlist', MEMBER, { links: 'https://youtu.be/a' }, 'restock');
  await handlers.command(denied);
  assert.equal(denied.replies[0].flags, EPHEMERAL);
  assert.match(denied.replies[0].content, /Only the owner and co-owners/);
  assert.equal(store.songs('g').length, 0);

  await handlers.command(interaction('playlist', OWNER, { links: 'https://youtu.be/a https://youtu.be/b' }, 'restock'));
  const coowner = interaction('playlist', COOWNER, { links: 'https://youtu.be/c', title: 'Song C' }, 'restock');
  await handlers.command(coowner);
  assert.match(coowner.replies[0].content, /1 new song/);
  assert.equal(store.songs('g').length, 3);

  for (const sub of ['remove', 'clear']) {
    const attempt = interaction('playlist', MEMBER, { number: 1, confirm: true }, sub);
    await handlers.command(attempt);
    assert.match(attempt.replies[0].content, /Only the owner/);
  }
  assert.equal(store.songs('g').length, 3);
  const unconfirmed = interaction('playlist', OWNER, { confirm: false }, 'clear');
  await handlers.command(unconfirmed);
  assert.equal(store.songs('g').length, 3);
  await handlers.command(interaction('playlist', OWNER, { confirm: true }, 'clear'));
  assert.equal(store.songs('g').length, 0);
});

test('everyone can show the playlist and get a random song', async () => {
  const { store, handlers } = setup();
  const empty = interaction('playlist', MEMBER, {}, 'show');
  await handlers.command(empty);
  assert.match(empty.replies[0].content, /empty/);
  store.addSongs('g', Array.from({ length: 12 }, (_, i) => ({ url: `https://youtu.be/${i}`, title: `Song ${i}` })), OWNER);
  const last = interaction('playlist', MEMBER, { page: 9 }, 'show');
  await handlers.command(last);
  const text = last.replies[0].content;
  assert.equal(last.replies[0].embeds, undefined, 'plain links, so Discord shows its players');
  assert.match(text, /page 3 of 3 · 12 songs · `\/playlist show page:1` for the start/);
  assert.match(text, /\*\*11\.\*\* \*\*Song 10\*\* https:\/\/youtu\.be\/10\n\*\*12\.\*\* \*\*Song 11\*\* https:\/\/youtu\.be\/11$/);
  const first = interaction('playlist', MEMBER, {}, 'show');
  await handlers.command(first);
  assert.equal(first.replies[0].content.split('\n').filter(line => line.includes('https://')).length, 5);
  const random = interaction('playlist', MEMBER, {}, 'random');
  await handlers.command(random);
  assert.match(random.replies[0].content, /Random pick: \*\*1\.\*\* \*\*Song 0\*\* https:\/\/youtu\.be\/0/);
  const play = interaction('playlist', MEMBER, { number: 3 }, 'play');
  await handlers.command(play);
  assert.match(play.replies[0].content, /\*\*3\.\*\* \*\*Song 2\*\* https:\/\/youtu\.be\/2$/);
  const missing = interaction('playlist', MEMBER, { number: 40 }, 'play');
  await handlers.command(missing);
  assert.match(missing.replies[0].content, /no song #40/);
});

test('trivia: wrong answers stay secret, the first right answer wins once', async () => {
  const { handlers } = setup();
  const ask = interaction('trivia', MEMBER);
  await handlers.command(ask);
  const buttons = ask.replies[0].components[0].components;
  assert.equal(buttons.length, 4);
  const press = (userId, customId) => {
    const out = [];
    return { customId, user: { id: userId }, message: { id: 'm1' }, out,
      reply: async m => out.push(['reply', m]), update: async m => out.push(['update', m]) };
  };
  const right = buttons.find(b => b.custom_id.endsWith(':0')).custom_id, wrong = buttons.find(b => !b.custom_id.endsWith(':0')).custom_id;
  const miss = press(MEMBER, wrong);
  await handlers.button(miss);
  assert.match(miss.out[0][1].content, /Not quite/);
  const again = press(MEMBER, right);
  await handlers.button(again);
  assert.match(again.out[0][1].content, /already answered/);
  const win = press(COOWNER, right);
  await handlers.button(win);
  assert.equal(win.out[0][0], 'update');
  assert.match(win.out[0][1].content, /got it first/);
  assert.deepEqual(win.out[0][1].components, []);
  const late = press(OWNER, right);
  await handlers.button(late);
  assert.match(late.out[0][1].content, /already got this one/);
});

test('!xp, !top and !help answer in chat; other messages are left alone', async () => {
  const { store, handlers } = setup();
  store.award('g', MEMBER, 120, 0);
  const sent = [];
  const message = (content, mentioned) => ({
    content, guildId: 'g', author: { id: MEMBER, username: 'member' },
    mentions: { users: { first: () => mentioned } },
    reply: async m => sent.push(m),
  });
  assert.equal(await handlers.prefixCommand(message('!xp')), true);
  const card = sent[0].embeds[0];
  assert.equal(card.fields.find(f => f.name === 'Level').value, '1');
  assert.equal(card.fields.find(f => f.name === 'Rank').value, '#1');
  assert.equal(await handlers.prefixCommand(message('!XP', { id: OWNER, username: 'owner' })), true);
  assert.equal(sent[1].embeds[0].fields.find(f => f.name === 'XP').value, '0');
  assert.equal(await handlers.prefixCommand(message('!top')), true);
  assert.match(sent[2].embeds[0].description, /🥇 <@300> · level 1 · 120 XP/);
  assert.equal(await handlers.prefixCommand(message('hello !xp')), false);
  assert.equal(await handlers.prefixCommand(message('!dance')), false);
  assert.ok(sent.every(m => m.allowedMentions.repliedUser === false));
});

test('fun commands reply without pinging anyone they were not meant to', async () => {
  const { handlers } = setup();
  const checks = [
    ['8ball', { question: '@everyone will it rain?' }],
    ['choose', { options: 'a, b' }],
    ['rate', { thing: '@everyone' }],
    ['ship', { first: { id: OWNER } }],
    ['roll', { dice: '2d6' }],
  ];
  for (const [name, values] of checks) {
    const i = interaction(name, MEMBER, values);
    await handlers.command(i);
    const reply = i.replies[0];
    assert.ok(reply.flags === EPHEMERAL || !reply.allowedMentions || reply.allowedMentions.parse?.length === 0, name);
  }
  const hug = interaction('hug', MEMBER, { member: { id: OWNER } });
  await handlers.command(hug);
  assert.deepEqual(hug.replies[0].allowedMentions, { users: [OWNER] });
  const poll = interaction('poll', MEMBER, { question: 'Best snack?', answers: 'chips, fruit' });
  await handlers.command(poll);
  assert.deepEqual(poll.replies[0].poll.answers, [{ text: 'chips' }, { text: 'fruit' }]);
  assert.equal(poll.replies[0].poll.duration, 24);
});

test('a failing command answers with an error instead of hanging', async () => {
  const { handlers } = setup();
  const broken = interaction('xp', MEMBER);
  broken.options.getUser = () => { throw new Error('boom'); };
  await handlers.command(broken);
  assert.match(broken.replies[0].content, /Something went wrong/);
});
