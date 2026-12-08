import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { createWorker } from '../src/index.js';
import { base64url, now, firebaseUser, checkTurnstile } from '../src/security.js';

const origin = 'https://discord.kelus.org';
const guild = '1554631820560044164', client = '1568489573259153468', member = '123456789012345678', role = '987654321098765432';
const encoder = new TextEncoder();
const js = data => Response.json(data);

function database() {
  const sql = new DatabaseSync(':memory:');
  sql.exec(readFileSync(new URL('../schema.sql', import.meta.url), 'utf8'));
  const db = {
    prepare(query) {
      const statement = sql.prepare(query);
      let values = [];
      return {
        bind(...args) { values = args; return this; },
        async first() { return statement.get(...values) || null; },
        async run() { return statement.run(...values); },
        async all() { return { results: statement.all(...values) }; }
      };
    },
    async batch(statements) {
      sql.exec('BEGIN');
      try { const values = []; for (const statement of statements) values.push(await statement.run()); sql.exec('COMMIT'); return values; }
      catch (error) { sql.exec('ROLLBACK'); throw error; }
    }
  };
  return { db, sql };
}

function fixture(options = {}) {
  const { db, sql } = database(), redeemed = new Set();
  let grants = 0, tokenExchanges = 0;
  const env = {
    APP_ORIGIN: origin, TURNSTILE_HOSTNAMES: 'discord.kelus.org', TURNSTILE_SITEKEY: 'public-sitekey', TURNSTILE_SECRET: 'test-secret',
    DISCORD_CLIENT_ID: client, DISCORD_GUILD_ID: guild, DISCORD_ROLE_ID: role, DISCORD_CLIENT_SECRET: 'test-client-secret', DISCORD_BOT_TOKEN: 'test-bot-token',
    DB: db, LIMITER: { async limit() { return { success: true }; } }, ASSETS: { async fetch() { return new Response('<html>Kelus</html>', { headers: { 'Content-Type': 'text/html' } }); } }
  };
  const fetcher = async (url, init) => {
    if (url.includes('siteverify')) {
      const token = init.body.get('response');
      assert.equal(init.body.get('secret'), env.TURNSTILE_SECRET);
      if (redeemed.has(token)) return js({ success: false, 'error-codes': ['timeout-or-duplicate'] });
      redeemed.add(token);
      return js({ success: true, hostname: 'discord.kelus.org', action: 'discord_verify', ...options.turnstile });
    }
    if (url.endsWith('/oauth2/token')) { tokenExchanges++; assert.ok(init.body.get('code_verifier')); return js({ access_token: 'test-access-token', scope: 'identify' }); }
    if (url.endsWith('/users/@me')) return js({ id: options.member || member, username: 'kelus-member' });
    if (url.includes('/roles/')) {
      grants++;
      assert.equal(url, `https://discord.com/api/v10/guilds/${guild}/members/${options.member || member}/roles/${role}`);
      assert.equal(init.method, 'PUT');
      assert.equal(init.headers.Authorization, 'Bot test-bot-token');
      return new Response(null, { status: options.roleStatus || 204 });
    }
    throw new Error('Unexpected network request: ' + url);
  };
  const worker = createWorker({ fetcher, authenticate: async request => {
    const uid = request.headers.get('Authorization')?.replace('Bearer ', '');
    if (!uid) throw new Error('Test requires an auth identity.');
    return { uid };
  } });
  const post = (path, data = {}, cookie = '', uid = 'kelus-user', extraHeaders = {}) => worker.fetch(new Request(origin + path, {
    method: 'POST', headers: { Origin: origin, Authorization: 'Bearer ' + uid, Cookie: cookie, 'Content-Type': 'application/json', ...extraHeaders }, body: JSON.stringify(data)
  }), env);
  async function connect(uid = 'kelus-user') {
    const response = await post('/api/connect', {}, '', uid);
    assert.equal(response.status, 200);
    const cookie = response.headers.get('Set-Cookie').split(';')[0];
    const oauth = new URL((await response.json()).url);
    return { cookie, oauth, async callback(state = oauth.searchParams.get('state')) {
      return worker.fetch(new Request(origin + '/oauth/discord/callback?code=one-time-code&state=' + state, { headers: { Cookie: cookie } }), env);
    } };
  }
  return { env, sql, worker, post, connect, count: () => ({ grants, tokenExchanges }) };
}

test('complete flow binds OAuth to the browser and grants only the configured role', async () => {
  const f = fixture(), c = await f.connect();
  assert.equal(c.oauth.searchParams.get('scope'), 'identify');
  assert.equal(c.oauth.searchParams.get('redirect_uri'), origin + '/oauth/discord/callback');
  assert.equal(c.oauth.searchParams.get('code_challenge_method'), 'S256');
  assert.equal(c.oauth.searchParams.get('state').length, 43);
  assert.equal((await c.callback()).headers.get('Location'), '/?connected=1');
  const session = await (await f.post('/api/session', {}, c.cookie)).json();
  assert.equal(session.discord.id, member);
  const verified = await f.post('/api/verify', { token: 'fresh-human-token', discordId: 'ignored-attacker-id', roleId: 'ignored-role' }, c.cookie);
  assert.equal(verified.status, 200);
  assert.deepEqual(await verified.json(), { verified: true, guildId: guild });
  assert.equal(f.count().grants, 1);
  assert.ok(f.sql.prepare('SELECT verified_at FROM account_links').get().verified_at);
  const replay = await f.post('/api/verify', { token: 'fresh-human-token' }, c.cookie);
  assert.equal(replay.status, 403);
  assert.equal(f.count().grants, 1);
});

test('OAuth rejects missing cookie, incorrect state, reused state, and foreign issuer', async () => {
  const f = fixture(), c = await f.connect();
  const noCookie = await f.worker.fetch(new Request(origin + '/oauth/discord/callback?code=x&state=' + c.oauth.searchParams.get('state')), f.env);
  assert.equal(noCookie.headers.get('Location'), '/?error=session');
  assert.equal((await c.callback('a'.repeat(43))).headers.get('Location'), '/?error=session');
  assert.equal(f.count().tokenExchanges, 0);
  assert.equal((await c.callback()).headers.get('Location'), '/?connected=1');
  assert.equal((await c.callback()).headers.get('Location'), '/?error=session');
  assert.equal(f.count().tokenExchanges, 1);
  const other = await f.connect();
  const mixed = await f.worker.fetch(new Request(origin + '/oauth/discord/callback?code=x&iss=https://evil.example&state=' + other.oauth.searchParams.get('state'), { headers: { Cookie: other.cookie } }), f.env);
  assert.equal(mixed.headers.get('Location'), '/?error=session');
  assert.equal(f.count().tokenExchanges, 1);
});

test('sessions expire, cannot cross Kelus accounts, and require Discord ownership', async () => {
  const f = fixture(), c = await f.connect();
  assert.equal((await f.post('/api/verify', { token: 'fresh' }, c.cookie)).status, 409);
  await c.callback();
  assert.equal((await f.post('/api/verify', { token: 'fresh' }, c.cookie, 'another-user')).status, 401);
  f.sql.exec('UPDATE verification_sessions SET expires = 0');
  assert.equal((await f.post('/api/verify', { token: 'fresh' }, c.cookie)).status, 401);
  assert.equal(f.count().grants, 0);
});

test('role failures are retryable and never show successful verification', async () => {
  for (const status of [403, 404, 429, 500]) {
    const f = fixture({ roleStatus: status }), c = await f.connect();
    await c.callback();
    assert.notEqual((await f.post('/api/verify', { token: 'fresh' }, c.cookie)).status, 200);
    assert.equal(f.sql.prepare('SELECT verified_at FROM account_links').get().verified_at, null);
    assert.equal(f.sql.prepare('SELECT status FROM verification_sessions').get().status, 'pending');
  }
});

test('concurrent submissions cannot race two Discord role grants', async () => {
  const f = fixture(), c = await f.connect();
  await c.callback();
  const responses = await Promise.all([
    f.post('/api/verify', { token: 'first-fresh-token' }, c.cookie),
    f.post('/api/verify', { token: 'second-fresh-token' }, c.cookie)
  ]);
  assert.deepEqual(responses.map(r => r.status).sort(), [200, 409]);
  assert.equal(f.count().grants, 1);
});

test('cancelled OAuth consumes the state and disconnect invalidates browser sessions', async () => {
  const f = fixture(), c = await f.connect();
  const cancelled = await f.worker.fetch(new Request(origin + '/oauth/discord/callback?error=access_denied&state=' + c.oauth.searchParams.get('state'), { headers: { Cookie: c.cookie } }), f.env);
  assert.equal(cancelled.headers.get('Location'), '/?error=cancelled');
  assert.equal((await c.callback()).headers.get('Location'), '/?error=session');
  assert.equal(f.count().tokenExchanges, 0);
  const valid = await f.connect(); await valid.callback();
  const disconnected = await f.post('/api/disconnect', {}, valid.cookie);
  assert.ok(disconnected.headers.get('Set-Cookie').includes('Max-Age=0'));
  assert.equal((await f.post('/api/session', {}, valid.cookie)).status, 401);
});

test('one Kelus account per Discord account, and one Discord account per Kelus account', async () => {
  const f = fixture(), c = await f.connect(); await c.callback();
  assert.equal((await f.post('/api/verify', { token: 'first' }, c.cookie)).status, 200);
  const other = await f.connect('another-kelus-user'); await other.callback();
  assert.equal((await f.post('/api/verify', { token: 'second' }, other.cookie, 'another-kelus-user')).status, 409);
  assert.equal(f.count().grants, 1);
  const separate = fixture();
  separate.sql.prepare('INSERT INTO account_links (uid, discord_id, guild_id) VALUES (?, ?, ?)').run('kelus-user', '333333333333333333', guild);
  const third = await separate.connect(); await third.callback();
  assert.equal((await separate.post('/api/verify', { token: 'third' }, third.cookie)).status, 409);
  assert.equal(separate.count().grants, 0);
});

test('origin, request size, rate limits, and configuration fail closed', async () => {
  const f = fixture();
  assert.equal((await f.post('/api/connect', {}, '', 'kelus-user', { Origin: 'https://evil.example' })).status, 403);
  assert.equal((await f.post('/api/connect', { data: 'x'.repeat(9000) })).status, 413);
  f.env.LIMITER = { async limit() { return { success: false }; } };
  assert.equal((await f.post('/api/connect')).status, 429);
  f.env.LIMITER = { async limit() { return { success: true }; } };
  f.env.TURNSTILE_SECRET = '';
  assert.equal((await f.post('/api/connect')).status, 503);
  const config = await (await f.worker.fetch(new Request(origin + '/api/config'), f.env)).json();
  assert.equal(config.ready, false);
  assert.equal(JSON.stringify(config).includes('test-bot-token'), false);
  assert.equal(JSON.stringify(config).includes('test-client-secret'), false);
});

test('Turnstile rejects host/action mismatches, nonboolean success, invalid tokens, errors and timeouts', async () => {
  const env = fixture().env;
  for (const result of [ { success: true, hostname: 'evil.example', action: 'discord_verify' }, { success: true, hostname: 'discord.kelus.org', action: 'login' }, { success: 'true', hostname: 'discord.kelus.org', action: 'discord_verify' }, { success: false }, null ]) {
    await assert.rejects(checkTurnstile('token', env, '127.0.0.1', async () => js(result)), e => e.status === 403);
  }
  for (const token of ['', null, 12, 'x'.repeat(2049)]) await assert.rejects(checkTurnstile(token, env, '', async () => { throw new Error('Should not fetch'); }), e => e.status === 403);
  for (const fetcher of [async () => new Response('bad', { status: 500 }), async () => new Response('not json'), async () => { throw new Error('Timeout'); }]) await assert.rejects(checkTurnstile('token', env, '', fetcher), e => e.status === 403);
  await assert.rejects(checkTurnstile('token', { ...env, TURNSTILE_HOSTNAMES: 'discord.kelus.org,localhost' }, '', async () => js({ success: true })), e => e.status === 503);
});

const rsa = await crypto.subtle.generateKey({ name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['sign', 'verify']);
const jwk = { ...await crypto.subtle.exportKey('jwk', rsa.publicKey), kid: 'test-google-key' };
async function jwt(claims = {}, signed = true) {
  const header = base64url(encoder.encode(JSON.stringify({ alg: signed ? 'RS256' : 'none', kid: jwk.kid })));
  const payload = base64url(encoder.encode(JSON.stringify({ aud: 'kelus-ide', iss: 'https://securetoken.google.com/kelus-ide', sub: 'real-kelus-user', exp: now() + 3600, iat: now(), auth_time: now(), firebase: { sign_in_provider: 'password' }, ...claims })));
  const signature = signed ? base64url(await crypto.subtle.sign('RSASSA-PKCS1-v1_5', rsa.privateKey, encoder.encode(header + '.' + payload))) : '';
  return header + '.' + payload + '.' + signature;
}
test('Firebase verifies actual RSA signatures and rejects unsigned, expired and foreign tokens', async () => {
  const fetcher = async () => js({ keys: [jwk] });
  const check = token => firebaseUser(new Request(origin, { headers: { Authorization: 'Bearer ' + token } }), fetcher);
  assert.equal((await check(await jwt())).uid, 'real-kelus-user');
  for (const claims of [{ aud: 'other-project' }, { iss: 'https://evil.example' }, { exp: 0 }, { iat: now() + 600 }, { auth_time: now() + 600 }, { exp: '999999999999' }, { sub: '' }, { firebase: { sign_in_provider: 'anonymous' } }]) await assert.rejects(check(await jwt(claims)), e => e.status === 401);
  await assert.rejects(check(await jwt({}, false)), e => e.status === 401);
  const token = await jwt();
  const pieces = token.split('.');
  pieces[1] = base64url(encoder.encode(JSON.stringify({ aud: 'kelus-ide', iss: 'https://securetoken.google.com/kelus-ide', sub: 'forged', exp: now() + 9999, iat: now(), auth_time: now() })));
  await assert.rejects(check(pieces.join('.')), e => e.status === 401);
});

test('Discord interactions require a valid signature, correct app/server and fresh timestamp', async () => {
  const f = fixture();
  const pair = await crypto.subtle.generateKey('Ed25519', true, ['sign', 'verify']);
  const hex = bytes => Buffer.from(bytes).toString('hex');
  f.env.DISCORD_PUBLIC_KEY = hex(await crypto.subtle.exportKey('raw', pair.publicKey));
  const signed = async (data, timestamp = String(now())) => {
    const raw = JSON.stringify(data);
    return new Request(origin + '/interactions', { method: 'POST', headers: { 'X-Signature-Timestamp': timestamp, 'X-Signature-Ed25519': hex(await crypto.subtle.sign('Ed25519', pair.privateKey, encoder.encode(timestamp + raw))) }, body: raw });
  };
  assert.deepEqual(await (await f.worker.fetch(await signed({ type: 1 }), f.env)).json(), { type: 1 });
  const interaction = { type: 2, application_id: client, guild_id: guild, member: { user: { id: member } }, data: { name: 'verify' } };
  const reply = await (await f.worker.fetch(await signed(interaction), f.env)).json();
  assert.equal(reply.data.flags, 64);
  assert.equal(reply.data.components[0].components[0].url, origin);
  assert.equal((await f.worker.fetch(await signed({ ...interaction, guild_id: '333333333333333333' }), f.env)).status, 403);
  assert.equal((await f.worker.fetch(await signed(interaction, String(now() - 600)), f.env)).status, 401);
  const request = await signed(interaction);
  assert.equal((await f.worker.fetch(new Request(request.url, { method: 'POST', headers: request.headers, body: '{}' }), f.env)).status, 401);
});

test('security headers prevent embedding and callback data is not cached', async () => {
  const f = fixture(), response = await f.worker.fetch(new Request(origin), f.env);
  assert.equal(response.headers.get('X-Frame-Options'), 'DENY');
  assert.equal(response.headers.get('Referrer-Policy'), 'no-referrer');
  assert.equal(response.headers.get('Cache-Control'), 'no-store');
  assert.ok(response.headers.get('Content-Security-Policy').includes("frame-ancestors 'none'"));
});
