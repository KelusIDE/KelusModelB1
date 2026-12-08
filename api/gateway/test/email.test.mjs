import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import worker from '../src/index.js';

const SCHEMA = readFileSync(new URL('../schema.sql', import.meta.url), 'utf8');
const ORIGIN = 'https://kani.kelus.org', LOCAL = 'http://127.0.0.1:8787';

function database() {
  const db = new DatabaseSync(':memory:');
  db.exec(SCHEMA);
  const statement = (sql, args = []) => ({
    bind: (...values) => statement(sql, values),
    first: async () => db.prepare(sql).get(...args) ?? null,
    run: async () => ({ meta: { changes: db.prepare(sql).run(...args).changes } }),
    all: async () => ({ results: db.prepare(sql).all(...args) }),
  });
  return { prepare: sql => statement(sql), db };
}

const environment = (overrides = {}) => ({ DB: database(), EMAIL_ENABLED: 'true', EMAIL_FROM_ADDRESS: 'noreply@kelus.org', EMAIL_FROM_NAME: 'Kelus', RESEND_API_KEY: 're_test',
  FIREBASE_PROJECT: 'kelus-ide', FIREBASE_AUTH_EMULATOR: 'true', ...overrides });
const encode = value => Buffer.from(JSON.stringify(value)).toString('base64url');
function emulatorToken(claims = {}) {
  const now = Math.floor(Date.now() / 1000);
  return `${encode({ alg: 'none' })}.${encode({ iss: 'https://securetoken.google.com/kelus-ide', aud: 'kelus-ide', sub: 'user-1', iat: now, auth_time: now, exp: now + 3600, email: 'Person@Example.com', email_verified: false, firebase: { sign_in_provider: 'password' }, ...claims })}.`;
}

function stubFetch(t, { resend = 200, oob = { oobLink: 'http://127.0.0.1:9099/emulator/action?mode=resetPassword&oobCode=abc' }, oobStatus = 200, update = 200 } = {}) {
  const calls = { emails: [], updates: [], oobs: [] };
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    const target = String(url), body = init.body ? JSON.parse(init.body) : null;
    if (target === 'https://api.resend.com/emails') { calls.emails.push({ body, auth: init.headers.Authorization }); return new Response(resend === 200 ? '{"id":"1"}' : '{"message":"bad key"}', { status: resend }); }
    if (target.endsWith('accounts:update')) { calls.updates.push(body); return new Response('{}', { status: update }); }
    if (target.endsWith('accounts:sendOobCode')) { calls.oobs.push(body); return new Response(JSON.stringify(oob), { status: oobStatus }); }
    throw new Error('unexpected fetch ' + target);
  });
  return calls;
}

async function post(env, path, body = {}, { token = emulatorToken(), origin = ORIGIN, base = LOCAL } = {}) {
  const pending = [];
  const headers = { 'Content-Type': 'application/json', Origin: origin, 'CF-Connecting-IP': '203.0.113.9' };
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await worker.fetch(new Request(base + path, { method: 'POST', headers, body: JSON.stringify(body) }), env, { waitUntil: p => pending.push(p) });
  await Promise.all(pending);
  return { status: response.status, body: await response.json(), headers: response.headers };
}
const codeOf = email => /(\d{6}) is your Kelus code/.exec(email.body.subject)[1];
const wrong = code => String((Number(code) + 1) % 1000000).padStart(6, '0');

test('a code goes to the address on the sign-in token, branded Kelus, and only its hash is kept', async t => {
  const calls = stubFetch(t), env = environment();
  const result = await post(env, '/v1/auth/email/code', { email: 'attacker@example.com' });
  assert.equal(result.status, 202);
  assert.equal(calls.emails.length, 1);
  const { body, auth } = calls.emails[0];
  assert.deepEqual(body.to, ['Person@Example.com']);
  assert.equal(body.from, 'Kelus <noreply@kelus.org>');
  assert.equal(auth, 'Bearer re_test');
  const code = codeOf(calls.emails[0]);
  assert.match(body.html, new RegExp(code));
  assert.match(body.html, /Verify your Kelus account/);
  assert.match(body.text, /Kani, the Kelus IDE/);
  const row = env.DB.db.prepare('SELECT * FROM auth_email_codes').get();
  assert.equal(row.uid, 'user-1');
  assert.ok(!JSON.stringify(row).includes(code));
  assert.ok(row.expires > Date.now() && row.expires <= Date.now() + 600000);
  assert.equal(result.headers.get('Access-Control-Allow-Origin'), ORIGIN);
});

test('the right code verifies the Firebase account once', async t => {
  const calls = stubFetch(t), env = environment();
  await post(env, '/v1/auth/email/code');
  const code = codeOf(calls.emails[0]);
  const result = await post(env, '/v1/auth/email/code/check', { code });
  assert.equal(result.status, 200);
  assert.deepEqual(result.body, { verified: true });
  assert.deepEqual(calls.updates, [{ localId: 'user-1', emailVerified: true }]);
  assert.equal((await post(env, '/v1/auth/email/code/check', { code })).body.error.code, 'code_expired');
  assert.equal(calls.updates.length, 1);
});

test('five wrong tries end a code, even if the right one comes next', async t => {
  const calls = stubFetch(t), env = environment();
  await post(env, '/v1/auth/email/code');
  const code = codeOf(calls.emails[0]);
  const answers = [];
  for (let i = 0; i < 5; i++) answers.push(await post(env, '/v1/auth/email/code/check', { code: wrong(code) }));
  assert.deepEqual(answers.map(a => a.status), [400, 400, 400, 400, 400]);
  assert.match(answers[0].body.error.message, /4 tries left/);
  assert.match(answers[3].body.error.message, /1 try left/);
  assert.equal(answers[4].body.error.code, 'code_expired');
  assert.equal((await post(env, '/v1/auth/email/code/check', { code })).body.error.code, 'code_expired');
  assert.equal(calls.updates.length, 0);
});

test('an expired code, a code for another account, and bad input do not verify', async t => {
  const calls = stubFetch(t), env = environment();
  await post(env, '/v1/auth/email/code');
  const code = codeOf(calls.emails[0]);
  assert.equal((await post(env, '/v1/auth/email/code/check', { code }, { token: emulatorToken({ sub: 'user-2' }) })).body.error.code, 'code_expired');
  assert.equal((await post(env, '/v1/auth/email/code/check', { code }, { token: emulatorToken({ email: 'other@example.com' }) })).body.error.code, 'code_expired');
  for (const bad of ['12345', '1234567', 'abcdef', 123456, null]) assert.equal((await post(env, '/v1/auth/email/code/check', { code: bad })).body.error.code, 'invalid_code');
  env.DB.db.exec('UPDATE auth_email_codes SET expires = 1');
  assert.equal((await post(env, '/v1/auth/email/code/check', { code })).body.error.code, 'code_expired');
  assert.equal(calls.updates.length, 0);
});

test('a new code replaces the old one, once a minute and eight times a day', async t => {
  const calls = stubFetch(t), env = environment();
  await post(env, '/v1/auth/email/code');
  const soon = await post(env, '/v1/auth/email/code');
  assert.equal(soon.status, 429);
  assert.equal(soon.headers.get('Retry-After'), '60');
  env.DB.db.exec('UPDATE auth_email_limits SET last_sent = 0');
  await post(env, '/v1/auth/email/code');
  assert.equal(calls.emails.length, 2);
  assert.equal((await post(env, '/v1/auth/email/code/check', { code: codeOf(calls.emails[0]) })).status, codeOf(calls.emails[0]) === codeOf(calls.emails[1]) ? 200 : 400);
  env.DB.db.exec("UPDATE auth_email_limits SET last_sent = 0, requests = 8 WHERE key LIKE 'uid:%'");
  assert.equal((await post(env, '/v1/auth/email/code')).status, 429);
});

test('code routes need a sign-in, a Kelus page and an unverified password account', async t => {
  const calls = stubFetch(t), env = environment();
  assert.equal((await post(env, '/v1/auth/email/code', {}, { token: null })).status, 401);
  assert.equal((await post(env, '/v1/auth/email/code', {}, { token: 'nonsense' })).status, 401);
  assert.equal((await post(env, '/v1/auth/email/code', {}, { origin: 'https://evil.example' })).status, 403);
  assert.deepEqual((await post(env, '/v1/auth/email/code', {}, { token: emulatorToken({ email_verified: true }) })).body, { verified: true });
  assert.deepEqual((await post(env, '/v1/auth/email/code', {}, { token: emulatorToken({ firebase: { sign_in_provider: 'google.com' } }) })).body, { verified: true });
  assert.equal(calls.emails.length, 0);
  for (const origin of ['https://ide.kelus.org', 'https://kelus.org']) assert.equal((await post(environment(), '/v1/auth/email/code', {}, { origin })).status, 202);
});

test('without its secrets or on when turned off, email answers 503 and sends nothing', async t => {
  const calls = stubFetch(t);
  for (const overrides of [{ RESEND_API_KEY: '' }, { EMAIL_ENABLED: 'false' }, { EMAIL_FROM_ADDRESS: '' }]) {
    assert.equal((await post(environment(overrides), '/v1/auth/email/code')).status, 503);
  }
  assert.equal((await post(environment({ FIREBASE_AUTH_EMULATOR: undefined }), '/v1/auth/email/code', {}, { base: 'https://kani-api.example' })).status, 503);
  assert.equal(calls.emails.length, 0);
});

test('a key Resend rejects gives a clear failure and logs its reason, not the key', async t => {
  stubFetch(t, { resend: 401 });
  const logged = [];
  t.mock.method(console, 'error', line => logged.push(line));
  const result = await post(environment(), '/v1/auth/email/code');
  assert.equal(result.status, 503);
  assert.match(logged.join(), /resend_rejected/);
  assert.ok(!logged.join().includes('re_test'));
});

test('a reset email goes out only for a real account, and the answer never shows which', async t => {
  const calls = stubFetch(t), env = environment();
  const known = await post(env, '/v1/auth/email/reset', { email: 'Person@Example.com' }, { token: null });
  assert.equal(known.status, 202);
  assert.equal(calls.emails[0].body.subject, 'Reset your Kelus password');
  assert.match(calls.emails[0].body.html, /oobCode=abc/);
  assert.deepEqual(calls.oobs[0], { requestType: 'PASSWORD_RESET', email: 'person@example.com', returnOobLink: true });
});

test('resetting an unknown email sends nothing and answers the same', async t => {
  const calls = stubFetch(t, { oob: { error: { message: 'EMAIL_NOT_FOUND' } }, oobStatus: 400 });
  const unknown = await post(environment(), '/v1/auth/email/reset', { email: 'nobody@example.com' }, { token: null });
  assert.equal(unknown.status, 202);
  assert.match(unknown.body.message, /If that email has a Kelus account/);
  assert.equal(calls.emails.length, 0);
});

test('outside the emulator, an unsigned token is refused', async t => {
  stubFetch(t);
  t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify({ keys: [] }), { headers: { 'Cache-Control': 'max-age=60' } }));
  const env = environment({ FIREBASE_AUTH_EMULATOR: undefined, FIREBASE_SERVICE_ACCOUNT: '{}' });
  assert.equal((await post(env, '/v1/auth/email/code', {}, { base: 'https://kani-api.example' })).status, 401);
});
