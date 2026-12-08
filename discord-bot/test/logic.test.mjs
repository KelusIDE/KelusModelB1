import test from 'node:test';
import assert from 'node:assert/strict';
import { SpamGuard, normalize, similarity, wordFlood } from '../src/spam.mjs';
import { levelCost, levelOf, progressBar, xpForMessage } from '../src/xp.mjs';
import { Store, MAX_SONGS } from '../src/store.mjs';
import { parseLinks, songText, cleanTitle } from '../src/music.mjs';
import { isStaff, roleNamesOf } from '../src/permissions.mjs';
import { choose, pollAnswers, rate, roll, rps, ship, triviaQuestion, TRIVIA, stableNumber } from '../src/fun.mjs';
import { COMMANDS } from '../src/commands.mjs';

const sequence = values => { let i = 0; return () => values[i++ % values.length]; };

test('normalize folds case, stretched letters, links, mentions and emoji', () => {
  assert.equal(normalize('HEYYYYY!!!   there'), 'heyy there');
  assert.equal(normalize('look https://x.com/a?b=1 <@123> <:kani:999>'), 'look link @ kani');
  assert.equal(normalize('Café'), 'cafe');
  assert.equal(normalize(''), '');
});

test('similar messages score high, different ones low', () => {
  assert.equal(similarity('buy my stuff', 'buy my stuff'), 1);
  assert.ok(similarity(normalize('free nitro here!!'), normalize('free nitro hereee')) >= 0.8);
  assert.ok(similarity('good morning everyone', 'what are you playing') < 0.5);
});

test('three similar messages inside 30 seconds are spam; the guard then forgets them', () => {
  const guard = new SpamGuard();
  assert.equal(guard.check('g:u', 'm1', 'join my server now', 0).spam, false);
  assert.equal(guard.check('g:u', 'm2', 'JOIN MY SERVER NOW!!', 5_000).spam, false);
  const verdict = guard.check('g:u', 'm3', 'join my servr now', 9_000);
  assert.equal(verdict.spam, true);
  assert.deepEqual(verdict.messageIds, ['m1', 'm2', 'm3']);
  assert.equal(guard.check('g:u', 'm4', 'join my server now', 10_000).spam, false, 'starts over after a hit');
});

test('normal chat, other people and old messages are not spam', () => {
  const guard = new SpamGuard();
  for (const [i, text] of ['hi', 'how are you', 'i am playing minecraft', 'lol', 'nice build'].entries()) {
    assert.equal(guard.check('g:u', `a${i}`, text, i * 1000).spam, false);
  }
  guard.check('g:a', 'b1', 'hello', 0);
  guard.check('g:b', 'b2', 'hello', 1000);
  assert.equal(guard.check('g:c', 'b3', 'hello', 2000).spam, false, 'three different people');
  guard.check('g:d', 'c1', 'same thing', 0);
  guard.check('g:d', 'c2', 'same thing', 10_000);
  assert.equal(guard.check('g:d', 'c3', 'same thing', 45_000).spam, false, 'the first one is older than 30 seconds');
  assert.equal(guard.check('g:e', 'd1', '', 0).spam, false, 'a picture alone');
  guard.sweep(10 ** 9);
  assert.equal(guard.recent.size, 0);
});

test('one word over and over in one message is spam', () => {
  assert.equal(wordFlood(normalize('lol lol lol lol lol lol lol lol')), true);
  assert.equal(wordFlood(normalize('the cat and the dog and the bird and the fish')), false);
  const verdict = new SpamGuard().check('g:u', 'x', 'spam spam spam spam spam spam spam spam spam', 0);
  assert.equal(verdict.spam, true);
  assert.deepEqual(verdict.messageIds, ['x']);
});

test('levels follow 5n² + 50n + 100', () => {
  assert.equal(levelCost(0), 100);
  assert.deepEqual(levelOf(0), { level: 0, into: 0, needed: 100 });
  assert.deepEqual(levelOf(99), { level: 0, into: 99, needed: 100 });
  assert.deepEqual(levelOf(100), { level: 1, into: 0, needed: 155 });
  assert.equal(levelOf(100 + 155 + 220).level, 3);
  assert.equal(progressBar(50, 100, 10), '█████░░░░░');
  assert.equal(xpForMessage(() => 0), 15);
  assert.equal(xpForMessage(() => 0.9999), 25);
});

test('XP: one award per minute, every message counted, ranks and top list', () => {
  const store = new Store(':memory:');
  assert.equal(store.award('g', 'a', 20, 0).awarded, true);
  assert.equal(store.award('g', 'a', 20, 30_000).awarded, false);
  const third = store.award('g', 'a', 20, 61_000);
  assert.deepEqual([third.awarded, third.before, third.after], [true, 20, 40]);
  store.award('g', 'b', 25, 0);
  store.award('other', 'c', 99, 0);
  assert.deepEqual(store.xp('g', 'a'), { xp: 40, messages: 3, rank: 1 });
  assert.deepEqual(store.xp('g', 'b'), { xp: 25, messages: 1, rank: 2 });
  assert.equal(store.xp('g', 'nobody').rank, 3);
  assert.deepEqual(store.top('g').map(r => r.user), ['a', 'b']);
  store.close();
});

test('playlist: add, duplicates, numbering, remove, clear, size limit', () => {
  const store = new Store(':memory:');
  const r = store.addSongs('g', [{ url: 'https://a.com/1', title: 'One' }, { url: 'https://a.com/2' }, { url: 'https://a.com/1' }], 'u', 1);
  assert.deepEqual(r, { added: 2, duplicates: 1, full: 0 });
  assert.deepEqual(store.songs('g').map(s => s.url), ['https://a.com/1', 'https://a.com/2']);
  assert.equal(store.songs('other').length, 0);
  assert.equal(store.removeSong('g', 1).title, 'One');
  assert.equal(store.removeSong('g', 5), null);
  assert.deepEqual(store.songs('g').map(s => s.url), ['https://a.com/2']);
  assert.equal(store.clearSongs('g'), 1);
  const many = Array.from({ length: MAX_SONGS + 3 }, (_, i) => ({ url: `https://a.com/${i}` }));
  assert.equal(store.addSongs('g', many, 'u').full, 3);
  store.close();
});

test('only real http(s) links are accepted; titles cannot break Markdown', () => {
  const { links, rejected } = parseLinks('https://youtu.be/abc  hello  javascript:alert(1) https://open.spotify.com/track/x,https://youtu.be/abc ftp://a.b/c', 'x');
  assert.deepEqual(links.map(l => l.url), ['https://youtu.be/abc', 'https://open.spotify.com/track/x']);
  assert.deepEqual(rejected, ['hello', 'javascript:alert(1)', 'ftp://a.b/c']);
  assert.equal(links[0].title, null, 'a title names a song only when one link is given');
  assert.equal(parseLinks('https://youtu.be/abc', 'My [Song](evil) @everyone').links[0].title, 'My Songevil everyone');
  assert.equal(parseLinks('https://user:pw@evil.com/').links.length, 0);
  assert.equal(parseLinks(Array.from({ length: 30 }, (_, i) => `https://a.com/${i}`).join(' ')).extra, 5);
  assert.equal(songText({ url: 'https://youtu.be/x', title: null }, 3), '**3.** https://youtu.be/x');
  assert.equal(songText({ url: 'https://youtu.be/x', title: 'My *Song*' }, 4), '**4.** **My Song** https://youtu.be/x');
  assert.equal(cleanTitle('a'.repeat(200)).length, 80);
});

test('owner and co-owner roles, in any spelling, may change the playlist', () => {
  assert.ok(isStaff({ userId: '1', ownerId: '1', roleNames: [] }));
  assert.ok(isStaff({ userId: '2', ownerId: '1', roleNames: ['Member', '👑 Owner'] }));
  assert.ok(isStaff({ userId: '2', ownerId: '1', roleNames: ['co owner'] }));
  assert.ok(isStaff({ userId: '2', ownerId: '1', roleNames: ['CO-OWNER'] }));
  assert.ok(!isStaff({ userId: '2', ownerId: '1', roleNames: ['Moderator', 'Owner fan club'] }));
  assert.ok(isStaff({ userId: '2', ownerId: '1', roleNames: ['DJ'] }, ['DJ']));
  const guild = { roles: { cache: new Map([['r1', { name: 'Owner' }]]) } };
  assert.deepEqual(roleNamesOf({ roles: ['r1', 'r2'] }, guild), ['Owner']);
  assert.deepEqual(roleNamesOf({ roles: { cache: [{ name: 'Co-Owner' }] } }), ['Co-Owner']);
});

test('fun commands', () => {
  assert.deepEqual(roll('2d6+3', sequence([0, 0.99])), { rolls: [1, 6], modifier: 3, total: 10, count: 2, sides: 6 });
  assert.equal(roll('d20', () => 0.5).total, 11);
  assert.ok(roll('50d6').error && roll('1d1').error && roll('abc').error && roll('1d6+5000').error);
  assert.deepEqual(rps('rock', () => 0), { bot: 'rock', result: 'tie' });
  assert.equal(rps('paper', () => 0).result, 'win');
  assert.equal(rps('scissors', () => 0).result, 'lose');
  assert.equal(choose('pizza, tacos or sushi', () => 0.99).choice, 'sushi');
  assert.equal(choose('just one'), null);
  assert.equal(ship('1', '2'), ship('2', '1'));
  assert.ok(ship('1', '2') >= 0 && ship('1', '2') <= 100);
  assert.equal(rate('Kani'), 10);
  assert.equal(rate('pizza'), rate('  PIZZA '));
  assert.equal(stableNumber('a'), stableNumber('a'));
  const q = triviaQuestion(() => 0.3);
  assert.equal(q.answers.length, 4);
  assert.deepEqual(q.answers.map(a => a.index).sort(), [0, 1, 2, 3]);
  assert.ok(TRIVIA.every(row => row.length === 5 && new Set(row.slice(1)).size === 4 && row.every(s => s.length <= 80)));
  assert.deepEqual(pollAnswers('yes, no, yes, maybe'), ['yes', 'no', 'maybe']);
  assert.equal(pollAnswers('only one'), null);
});

test('slash commands are valid Discord definitions', () => {
  const names = new Set();
  const check = (option, depth) => {
    assert.match(option.name, /^[a-z0-9_-]{1,32}$/);
    assert.ok(option.description.length >= 1 && option.description.length <= 100, option.name);
    for (const child of option.options || []) check(child, depth + 1);
    const required = (option.options || []).map(o => Boolean(o.required));
    assert.deepEqual(required, [...required].sort((a, b) => b - a), `${option.name}: required options come first`);
  };
  for (const command of COMMANDS) {
    assert.ok(!names.has(command.name));
    names.add(command.name);
    check(command, 0);
  }
  assert.ok(COMMANDS.length <= 100);
});

test('raw Discord interactions become handler objects, and replies become interaction responses', async () => {
  const { fromApi, toApiMessage } = await import('../src/interactions.mjs');
  const { interaction, result } = fromApi({
    type: 2, guild_id: 'g', member: { user: { id: '300', username: 'm', global_name: 'Mem', avatar: null }, roles: ['r1'] },
    data: { name: 'playlist', options: [{ type: 1, name: 'restock', options: [{ name: 'links', value: 'https://a.com' }, { name: 'page', value: 2 }] }],
      resolved: { users: { 400: { id: '400', username: 'x', avatar: 'a_abc' } } } },
  });
  assert.equal(interaction.options.getSubcommand(), 'restock');
  assert.equal(interaction.options.getString('links'), 'https://a.com');
  assert.equal(interaction.options.getInteger('page'), 2);
  assert.equal(interaction.options.getString('title'), null);
  assert.equal(interaction.options.getUser('member'), null);
  assert.equal(interaction.user.globalName, 'Mem');
  assert.match(interaction.user.displayAvatarURL(), /embed\/avatars\/\d\.png$/);
  assert.equal(result(), null);
  await interaction.reply({ content: 'hi', flags: 64, allowedMentions: { users: ['400'] } });
  assert.deepEqual(result(), { type: 4, data: { content: 'hi', flags: 64, allowed_mentions: { parse: [], users: ['400'] } } });
  const user = fromApi({ data: { options: [{ name: 'member', value: '400' }], resolved: { users: { 400: { id: '400', username: 'x', avatar: 'a_abc' } } } } }).interaction.options.getUser('member');
  assert.match(user.displayAvatarURL({ size: 512 }), /avatars\/400\/a_abc\.gif\?size=512$/);
  assert.deepEqual(toApiMessage({ poll: { question: { text: 'Q' }, answers: [{ text: 'a' }, { text: 'b' }], duration: 24, allowMultiselect: false } }).poll,
    { question: { text: 'Q' }, answers: [{ poll_media: { text: 'a' } }, { poll_media: { text: 'b' } }], duration: 24, allow_multiselect: false });
  assert.deepEqual(toApiMessage({ content: 'x' }).allowed_mentions, { parse: [] });
});

test('the gateway reports XP to the Worker with its key', async () => {
  const { RemoteStore } = await import('../src/remote.mjs');
  const calls = [];
  const store = new RemoteStore('https://w.example/', 'k1', async (url, init) => {
    calls.push([url, init.method || 'GET', init.headers.Authorization, init.body]);
    return Response.json(url.includes('award') ? { awarded: true, before: 0, after: 20 } : { xp: 20, messages: 1, rank: 1 });
  });
  assert.deepEqual(await store.award('g', '300', 99), { awarded: true, before: 0, after: 20 });
  assert.equal((await store.xp('g', '300')).rank, 1);
  assert.deepEqual(calls[0], ['https://w.example/bot/award', 'POST', 'Bearer k1', '{"user":"300"}']);
  assert.equal(calls[1][0], 'https://w.example/bot/xp?user=300');
  const failing = new RemoteStore('https://w.example', 'k1', async () => new Response('no', { status: 401 }));
  await assert.rejects(failing.xp('g', '1'), /answered 401/);
});

test('trivia answers are remembered per person and only one win counts', () => {
  const store = new Store(':memory:');
  assert.equal(store.triviaAnswer('m', 'a', 1), true);
  assert.equal(store.triviaAnswer('m', 'a', 2), false);
  assert.equal(store.triviaWin('m', 3), true);
  assert.equal(store.triviaWin('m', 4), false);
  store.forgetTrivia(10);
  assert.equal(store.triviaAnswer('m', 'a', 11), true);
  store.close();
});
