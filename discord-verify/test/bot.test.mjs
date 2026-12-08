import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { createWorker } from '../src/index.js';
import { now } from '../src/security.js';

const origin = 'https://discord.kelus.org';
const guild = '1554631820560044164', client = '1568489573259153468';
const OWNER = '111111111111111111', COOWNER = '222222222222222222', MEMBER = '333333333333333333';
const COOWNER_ROLE = '444444444444444444', MEMBER_ROLE = '555555555555555555';
const encoder = new TextEncoder();
const hex = bytes => Buffer.from(bytes).toString('hex');

function database() {
  const sql = new DatabaseSync(':memory:');
  sql.exec(readFileSync(new URL('../schema.sql', import.meta.url), 'utf8'));
  const prepare = query => {
    const statement = sql.prepare(query);
    let values = [];
    return {
      bind(...args) { values = args; return this; },
      async first() { return statement.get(...values) || null; },
      async run() { const r = statement.run(...values); return { meta: { changes: Number(r.changes) } }; },
      async all() { return { results: statement.all(...values) }; },
    };
  };
  return { sql, db: { prepare, async batch(list) { const out = []; for (const s of list) out.push(await s.run()); return out; } } };
}

async function fixture() {
  const { db, sql } = database(), pair = await crypto.subtle.generateKey('Ed25519', true, ['sign', 'verify']);
  const discord = [];
  const env = {
    APP_ORIGIN: origin, DISCORD_CLIENT_ID: client, DISCORD_GUILD_ID: guild, DISCORD_BOT_TOKEN: 'test-bot-token', BOT_API_KEY: 'worker-key',
    DISCORD_PUBLIC_KEY: hex(await crypto.subtle.exportKey('raw', pair.publicKey)), DB: db,
  };
  const fetcher = async (url, init = {}) => {
    discord.push([url, init.method || 'GET', init.body ? JSON.parse(init.body) : null]);
    assert.equal(init.headers.Authorization, 'Bot test-bot-token');
    if (url === `https://discord.com/api/v10/guilds/${guild}`) {
      return Response.json({ id: guild, owner_id: OWNER, roles: [{ id: COOWNER_ROLE, name: 'Co-Owner' }, { id: MEMBER_ROLE, name: '__Member__' }] });
    }
    if (url.endsWith(`/applications/${client}/guilds/${guild}/commands`)) {
      return Response.json(init.method === 'PUT' ? JSON.parse(init.body) : [{ id: '9', name: 'verify', description: 'old' }, { id: '8', name: 'other', description: 'Someone else', type: 1 }]);
    }
    throw new Error('Unexpected network request: ' + url);
  };
  const worker = createWorker({ fetcher });
  const send = async data => {
    const raw = JSON.stringify(data), timestamp = String(now());
    const signature = hex(await crypto.subtle.sign('Ed25519', pair.privateKey, encoder.encode(timestamp + raw)));
    const response = await worker.fetch(new Request(origin + '/interactions', { method: 'POST', headers: { 'X-Signature-Timestamp': timestamp, 'X-Signature-Ed25519': signature }, body: raw }), env);
    return response.json();
  };
  const member = (id, roles) => ({ user: { id, username: `user-${id.slice(0, 3)}`, avatar: null }, roles });
  const people = { [OWNER]: member(OWNER, []), [COOWNER]: member(COOWNER, [COOWNER_ROLE, MEMBER_ROLE]), [MEMBER]: member(MEMBER, [MEMBER_ROLE]) };
  const command = (who, name, options = [], resolved) => send({ type: 2, application_id: client, guild_id: guild, member: people[who], data: { name, options, ...(resolved ? { resolved } : {}) } });
  const sub = (name, options = []) => [{ type: 1, name, options }];
  const api = (path, init = {}, key = 'worker-key') => worker.fetch(new Request(origin + path, { ...init, headers: { Authorization: 'Bearer ' + key } }), env);
  return { env, sql, send, command, sub, api, discord, people };
}

test('only the server owner and Co-Owners can restock, remove and clear the playlist', async () => {
  const f = await fixture();
  const denied = await f.command(MEMBER, 'playlist', f.sub('restock', [{ name: 'links', value: 'https://youtu.be/a' }]));
  assert.equal(denied.data.flags, 64);
  assert.match(denied.data.content, /Only the owner and co-owners/);
  const owner = await f.command(OWNER, 'playlist', f.sub('restock', [{ name: 'links', value: 'https://youtu.be/a https://youtu.be/b not-a-link' }]));
  assert.equal(owner.type, 4);
  assert.match(owner.data.content, /2 new songs/);
  assert.match(owner.data.content, /not-a-link/);
  const coowner = await f.command(COOWNER, 'playlist', f.sub('restock', [{ name: 'links', value: 'https://youtu.be/c' }, { name: 'title', value: 'Song C' }]));
  assert.match(coowner.data.content, /1 new song/);
  assert.equal(f.discord.filter(([url]) => url.endsWith(guild)).length, 1, 'server roles are looked up once and kept');

  const shown = await f.command(MEMBER, 'playlist', f.sub('show'));
  assert.match(shown.data.content, /\n\n\*\*1\.\*\* https:\/\/youtu\.be\/a\n\*\*2\.\*\* https:\/\/youtu\.be\/b\n\*\*3\.\*\* \*\*Song C\*\* https:\/\/youtu\.be\/c$/);
  for (const [name, options] of [['remove', [{ name: 'number', value: 1 }]], ['clear', [{ name: 'confirm', value: true }]]]) {
    assert.match((await f.command(MEMBER, 'playlist', f.sub(name, options))).data.content, /Only the owner/);
  }
  assert.match((await f.command(COOWNER, 'playlist', f.sub('remove', [{ name: 'number', value: 1 }]))).data.content, /Removed \*\*youtu\.be\*\*/);
  assert.match((await f.command(OWNER, 'playlist', f.sub('clear', [{ name: 'confirm', value: true }]))).data.content, /2 songs removed/);
  assert.equal(f.sql.prepare('SELECT COUNT(*) AS n FROM bot_songs').get().n, 0);
});

test('fun commands, XP cards and polls answer as interaction responses without pings', async () => {
  const f = await fixture();
  const ball = await f.command(MEMBER, '8ball', [{ name: 'question', value: '@everyone yes?' }]);
  assert.deepEqual(ball.data.allowed_mentions, { parse: [] });
  const hug = await f.command(MEMBER, 'hug', [{ name: 'member', value: OWNER }], { users: { [OWNER]: f.people[OWNER].user } });
  assert.deepEqual(hug.data.allowed_mentions, { parse: [], users: [OWNER] });
  const poll = await f.command(MEMBER, 'poll', [{ name: 'question', value: 'Snack?' }, { name: 'answers', value: 'chips, fruit' }]);
  assert.deepEqual(poll.data.poll.answers, [{ poll_media: { text: 'chips' } }, { poll_media: { text: 'fruit' } }]);
  const xp = await f.command(MEMBER, 'xp');
  assert.equal(xp.data.embeds[0].fields.find(x => x.name === 'Level').value, '0');
  const unknown = await f.command(MEMBER, 'nope');
  assert.match(unknown.data.content, /do not know that command/);
});

test('trivia buttons: one answer per person, the first right answer edits the question', async () => {
  const f = await fixture();
  const asked = await f.command(MEMBER, 'trivia');
  const buttons = asked.data.components[0].components;
  const right = buttons.find(b => b.custom_id.endsWith(':0')).custom_id, wrong = buttons.find(b => !b.custom_id.endsWith(':0')).custom_id;
  const press = (who, customId, content = asked.data.content) => f.send({ type: 3, application_id: client, guild_id: guild, member: f.people[who],
    message: { id: '999999999999999999', content }, data: { custom_id: customId, component_type: 2 } });
  assert.match((await press(MEMBER, wrong)).data.content, /Not quite/);
  assert.match((await press(MEMBER, right)).data.content, /already answered/);
  const win = await press(COOWNER, right);
  assert.equal(win.type, 7);
  assert.match(win.data.content, /got it first/);
  assert.deepEqual(win.data.components, []);
  assert.match((await press(OWNER, right, win.data.content)).data.content, /already got this one/);
});

test('/verify still answers as before', async () => {
  const f = await fixture();
  const reply = await f.command(MEMBER, 'verify');
  assert.equal(reply.data.flags, 64);
  assert.equal(reply.data.components[0].components[0].url, origin);
});

test('the gateway API needs the Worker key; awards XP once a minute; registers every command', async () => {
  const f = await fixture();
  assert.equal((await f.api('/bot/xp?user=' + MEMBER, {}, 'wrong')).status, 401);
  assert.equal((await f.api('/bot/xp?user=' + MEMBER, {}, '')).status, 401);
  delete f.env.BOT_API_KEY;
  assert.equal((await f.api('/bot/xp?user=' + MEMBER)).status, 401, 'no key configured: closed');
  f.env.BOT_API_KEY = 'worker-key';
  const award = () => f.api('/bot/award', { method: 'POST', body: JSON.stringify({ user: MEMBER }) }).then(r => r.json());
  const first = await award();
  assert.equal(first.awarded, true);
  assert.ok(first.after >= 15 && first.after <= 25);
  assert.equal((await award()).awarded, false);
  assert.equal((await f.api('/bot/award', { method: 'POST', body: JSON.stringify({ user: 'x' }) })).status, 400);
  const card = await (await f.api('/bot/xp?user=' + MEMBER)).json();
  assert.deepEqual([card.xp, card.messages, card.rank], [first.after, 2, 1]);
  assert.deepEqual((await (await f.api('/bot/top')).json()).map(r => r.user), [MEMBER]);
  const registered = await (await f.api('/bot/register', { method: 'POST' })).json();
  assert.ok(registered.registered.includes('verify') && registered.registered.includes('playlist'));
  assert.deepEqual(registered.kept, ['other'], 'commands this bot does not define are kept');
  const put = f.discord.filter(([, method]) => method === 'PUT');
  assert.equal(put.length, 1, 'one bulk request');
  assert.deepEqual(put[0][2].map(c => c.name), [...registered.registered, 'other']);
  assert.equal((await f.api('/bot/other')).status, 404);
});
