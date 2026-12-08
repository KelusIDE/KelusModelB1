import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import worker from '../src/index.js';

const SCHEMA = readFileSync(new URL('../../api/gateway/schema.sql', import.meta.url), 'utf8');
const pair = await crypto.subtle.generateKey({ name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['sign', 'verify']);
const JWK = { ...await crypto.subtle.exportKey('jwk', pair.publicKey), kid: 'test-kid', alg: 'RS256', use: 'sig' };
const ORIGIN = 'https://kani.kelus.org';

function database() {
  const db = new DatabaseSync(':memory:');
  db.exec(SCHEMA);
  const statement = (sql, args = []) => ({
    bind: (...values) => statement(sql, values),
    first: async () => db.prepare(sql).get(...args) ?? null,
    run: async () => ({ meta: { changes: db.prepare(sql).run(...args).changes } }),
  });
  return { prepare: sql => statement(sql), db };
}
const allow = { limit: async () => ({ success: true }) };
const environment = () => ({ DB: database(), PER_VISITOR: allow, OVERALL: allow, LANGSEARCH_API_KEY: 'ls-test', FIREBASE_PROJECT: 'kelus-ide',
  ANON_DAILY_LOOKUPS: '2', DAILY_LOOKUPS: '3', PLUS_DAILY_LOOKUPS: '5', LOOKUP_SALT: 'salt' });

const encode = value => Buffer.from(JSON.stringify(value)).toString('base64url');
async function idToken(sub) {
  const now = Math.floor(Date.now() / 1000);
  const body = encode({ alg: 'RS256', kid: 'test-kid', typ: 'JWT' }) + '.' + encode({ iss: 'https://securetoken.google.com/kelus-ide', aud: 'kelus-ide', sub,
    iat: now - 10, auth_time: now - 10, exp: now + 3600, email_verified: true, firebase: { sign_in_provider: 'google.com' } });
  return body + '.' + Buffer.from(await crypto.subtle.sign('RSASSA-PKCS1-v1_5', pair.privateKey, new TextEncoder().encode(body))).toString('base64url');
}

function network(t) {
  let upstream = 0;
  t.mock.method(globalThis, 'fetch', async url => {
    if (String(url).includes('securetoken@system.gserviceaccount.com')) return Response.json({ keys: [JWK] });
    upstream++;
    return Response.json({ data: { webPages: { value: [{ name: 'Result', url: 'https://example.com', snippet: 'text' }] } } });
  });
  return () => upstream;
}

const search = (env, { token, ip = '203.0.113.7', query = 'kelus' } = {}) => {
  const text = JSON.stringify({ query });
  return worker.fetch(new Request('https://kani-search.test/search', { method: 'POST', body: text, headers: { Origin: ORIGIN, 'Content-Type': 'application/json',
    'Content-Length': String(text.length), 'CF-Connecting-IP': ip, ...(token && { Authorization: `Bearer ${token}` }) } }), env, { waitUntil() {} });
};

test('visitors get a small daily allowance per address, kept only as a hash', async t => {
  const upstream = network(t);
  const env = environment();
  for (let i = 1; i <= 2; i++) {
    const ok = await search(env);
    assert.equal(ok.status, 200);
    assert.deepEqual([ok.headers.get('X-Lookups-Used'), ok.headers.get('X-Lookups-Limit'), ok.headers.get('X-Lookups-Plan')], [String(i), '2', 'visitor']);
    assert.match(ok.headers.get('Access-Control-Expose-Headers'), /X-Lookups-Used/);
  }
  const over = await search(env);
  assert.equal(over.status, 429);
  const body = await over.json();
  assert.equal(body.code, 'daily_limit_reached');
  assert.match(body.error, /Sign in for 3 a day, or get Kani Plus for 5: https:\/\/kani\.kelus\.org\/plus\//);
  assert.ok(Number(over.headers.get('Retry-After')) > 0);
  assert.equal(upstream(), 2, 'the refused lookup never reached the paid service');
  assert.equal((await search(env, { ip: '198.51.100.9' })).status, 200, 'another address has its own allowance');
  const rows = env.DB.db.prepare('SELECT who FROM web_usage').all().map(r => r.who);
  assert.ok(rows.every(who => /^ip:[0-9a-f]{32}$/.test(who)) && !rows.some(who => who.includes('203.0.113.7')));
  assert.equal((await search(env, { query: '' })).status, 400);
  assert.equal(env.DB.db.prepare("SELECT SUM(lookups) AS n FROM web_usage").get().n, 3, 'a bad request is not counted');
});

test('signed-in accounts get their plan: Free, then Kani Plus once paid; a bad token counts as a visitor', async t => {
  network(t);
  const env = environment();
  const free = await idToken('user-free');
  for (let i = 0; i < 3; i++) assert.equal((await search(env, { token: free })).status, 200);
  const stop = await search(env, { token: free });
  assert.equal(stop.status, 429);
  assert.match((await stop.json()).error, /Kani Plus gives 5 a day for \$5\/month/);

  env.DB.db.prepare('INSERT INTO plans (uid, customer, subscription, status, period_end, updated) VALUES (?, ?, ?, ?, ?, ?)')
    .run('user-plus', 'cus_1', 'sub_1', 'active', Math.floor(Date.now() / 1000) + 86400, Date.now());
  const plus = await idToken('user-plus');
  for (let i = 0; i < 5; i++) {
    const ok = await search(env, { token: plus });
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get('X-Lookups-Plan'), 'plus');
  }
  assert.equal((await search(env, { token: plus })).status, 429);
  const forged = await search(env, { token: free.slice(0, -4) + 'AAAA', ip: '192.0.2.1' });
  assert.equal(forged.headers.get('X-Lookups-Plan'), 'visitor');
});
