import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import worker from '../src/index.js';
import { planOf, verifySignature } from '../src/billing.js';

const SCHEMA = readFileSync(new URL('../schema.sql', import.meta.url), 'utf8');
const pair = await crypto.subtle.generateKey({ name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['sign', 'verify']);
const JWK = { ...await crypto.subtle.exportKey('jwk', pair.publicKey), kid: 'test-kid', alg: 'RS256', use: 'sig' };
const PAGE = 'https://kani.kelus.org', WHSEC = 'whsec_test_secret', PERIOD_END = Math.floor(Date.now() / 1000) + 30 * 86400;

function database() {
  const db = new DatabaseSync(':memory:');
  db.exec(SCHEMA);
  const statement = (sql, args = []) => ({
    bind: (...values) => statement(sql, values),
    first: async () => db.prepare(sql).get(...args) ?? null,
    run: async () => ({ meta: { changes: db.prepare(sql).run(...args).changes } }),
    all: async () => ({ results: db.prepare(sql).all(...args).map(row => ({ ...row })) }),
  });
  return { prepare: sql => statement(sql), db };
}
const limiter = limit => { const counts = new Map(); return { limit: async ({ key }) => { counts.set(key, (counts.get(key) || 0) + 1); return { success: counts.get(key) <= limit }; } }; };
const environment = (extra = {}) => ({ DB: database(), PER_KEY: limiter(100), PER_KEY_PLUS: limiter(100), PER_ACCOUNT: limiter(100),
  BACKEND_URL: 'https://backend.test', BACKEND_SECRET: 'backend-secret', FIREBASE_PROJECT: 'kelus-ide', STRIPE_SECRET_KEY: 'sk_test_x',
  STRIPE_WEBHOOK_SECRET: WHSEC, STRIPE_PRICE_PLUS: 'price_plus', ...extra });

const encode = value => Buffer.from(JSON.stringify(value)).toString('base64url');
async function idToken(sub = 'user-1') {
  const now = Math.floor(Date.now() / 1000);
  const body = encode({ alg: 'RS256', kid: 'test-kid', typ: 'JWT' }) + '.' + encode({ iss: 'https://securetoken.google.com/kelus-ide', aud: 'kelus-ide', sub,
    iat: now - 10, auth_time: now - 10, exp: now + 3600, email: `${sub}@example.com`, email_verified: true, firebase: { sign_in_provider: 'password' } });
  return body + '.' + Buffer.from(await crypto.subtle.sign('RSASSA-PKCS1-v1_5', pair.privateKey, new TextEncoder().encode(body))).toString('base64url');
}

// Google's signing keys, Stripe and the backend, all faked; every request is recorded.
function network(t, subscriptions) {
  const sent = [];
  t.mock.method(globalThis, 'fetch', async (url, options = {}) => {
    url = String(url);
    if (url.includes('securetoken@system.gserviceaccount.com')) return Response.json({ keys: [JWK] });
    sent.push({ url, options });
    if (url === 'https://api.stripe.com/v1/checkout/sessions') return Response.json({ id: 'cs_1', url: 'https://checkout.stripe.com/c/pay/cs_1' });
    if (url === 'https://api.stripe.com/v1/billing_portal/sessions') return Response.json({ url: 'https://billing.stripe.com/p/session/1' });
    const sub = url.match(/subscriptions\/(.+)$/);
    if (sub) return Response.json(subscriptions[decodeURIComponent(sub[1])]);
    if (url.startsWith('https://backend.test')) return Response.json({ object: 'chat.completion', choices: [{ message: { content: 'Hi!' } }] });
    throw new Error('unexpected request ' + url);
  });
  return sent;
}

const call = async (env, method, path, { token, body, headers = {} } = {}) => {
  const waiting = [];
  const response = await worker.fetch(new Request('https://kani-api.test' + path, { method, body: typeof body === 'string' ? body : body && JSON.stringify(body),
    headers: { ...(token && { Authorization: `Bearer ${token}` }), Origin: PAGE, 'Content-Type': 'application/json', ...headers } }), env, { waitUntil: p => waiting.push(p) });
  await Promise.all(waiting);
  return response;
};

async function signed(payload, secret = WHSEC, at = Math.floor(Date.now() / 1000)) {
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const mac = Buffer.from(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${at}.${payload}`))).toString('hex');
  return `t=${at},v1=${mac}`;
}
const event = (id, type, object) => JSON.stringify({ id, type, data: { object } });
const hook = async (env, payload, signature) => call(env, 'POST', '/v1/billing/webhook', { body: payload, headers: { 'Stripe-Signature': signature ?? await signed(payload) } });

test('Stripe signatures: right secret and fresh time only', async () => {
  const payload = '{"id":"evt_1"}';
  assert.equal(await verifySignature(payload, await signed(payload), WHSEC), true);
  assert.equal(await verifySignature(payload, await signed(payload, 'whsec_other'), WHSEC), false);
  assert.equal(await verifySignature(payload + ' ', await signed(payload), WHSEC), false);
  assert.equal(await verifySignature(payload, await signed(payload, WHSEC, Math.floor(Date.now() / 1000) - 3600), WHSEC), false);
  assert.equal(await verifySignature(payload, 'v1=abc', WHSEC), false);
  assert.equal(await verifySignature(payload, await signed(payload), ''), false);
});

test('a free account sees its plan and limits, and checkout opens a Stripe subscription page for it', async t => {
  const sent = network(t, {});
  const env = environment();
  const token = await idToken();
  const status = await (await call(env, 'GET', '/v1/billing', { token })).json();
  assert.equal(status.plan, 'free');
  assert.deepEqual([status.limits.api_daily, status.limits.web_daily, status.can_upgrade, status.can_manage], [300, 30, true, false]);
  const opened = await call(env, 'POST', '/v1/billing/checkout', { token });
  assert.equal(opened.headers.get('Access-Control-Allow-Origin'), PAGE);
  assert.equal((await opened.json()).url, 'https://checkout.stripe.com/c/pay/cs_1');
  const form = new URLSearchParams(sent.at(-1).options.body);
  assert.equal(sent.at(-1).options.headers.Authorization, 'Bearer sk_test_x');
  assert.deepEqual([form.get('mode'), form.get('line_items[0][price]'), form.get('client_reference_id'), form.get('subscription_data[metadata][uid]'), form.get('customer_email')],
    ['subscription', 'price_plus', 'user-1', 'user-1', 'user-1@example.com']);
  assert.match(form.get('success_url'), /^https:\/\/kani\.kelus\.org\/plus\//);
  assert.equal((await call(environment({ STRIPE_SECRET_KEY: undefined }), 'POST', '/v1/billing/checkout', { token })).status, 503);
  assert.equal((await call(env, 'GET', '/v1/billing')).status, 401);
  assert.equal((await call(env, 'POST', '/v1/billing/portal', { token })).status, 404, 'no billing yet');
});

test('the webhook turns Plus on and off; Plus raises the API limit and goes first in the backend queue', async t => {
  const subscriptions = { sub_1: { id: 'sub_1', customer: 'cus_1', status: 'active', items: { data: [{ current_period_end: PERIOD_END }] }, metadata: { uid: 'user-1' } } };
  const sent = network(t, subscriptions);
  const env = environment({ DAILY_REQUESTS: '2', PLUS_DAILY_REQUESTS: '4' });
  const token = await idToken();
  const { key } = await (await call(env, 'POST', '/v1/keys', { token, body: { name: 'app' } })).json();
  const ask = () => call(env, 'POST', '/v1/chat/completions', { token: key, body: { messages: [{ role: 'user', content: 'hi' }] } });
  assert.equal((await ask()).status, 200);
  assert.equal(sent.at(-1).options.headers['X-Kani-Priority'], undefined);
  assert.equal((await ask()).status, 200);
  const over = await (await ask()).json();
  assert.equal(over.error.code, 'daily_limit_reached');
  assert.match(over.error.message, /Kani Plus for 4 a day: https:\/\/kani\.kelus\.org\/plus\//);

  assert.equal((await hook(env, event('evt_x', 'checkout.session.completed', {}), 't=1,v1=00')).status, 400);
  const done = event('evt_1', 'checkout.session.completed', { mode: 'subscription', subscription: 'sub_1', customer: 'cus_1', client_reference_id: 'user-1' });
  assert.equal((await hook(env, done)).status, 200);
  assert.equal((await (await hook(env, done)).json()).duplicate, true);
  const plus = await (await call(env, 'GET', '/v1/billing', { token })).json();
  assert.deepEqual([plus.plan, plus.limits.api_daily, plus.limits.web_daily, plus.can_manage, plus.today.api], ['plus', 4, 500, true, 2]);
  assert.equal(plus.renews_at, new Date(PERIOD_END * 1000).toISOString());
  assert.equal((await ask()).status, 200, 'Plus has room again today');
  assert.equal(sent.at(-1).options.headers['X-Kani-Priority'], '1');
  assert.equal((await (await call(env, 'POST', '/v1/billing/checkout', { token })).json()).error.code, 'already_plus');
  assert.equal((await (await call(env, 'POST', '/v1/billing/portal', { token })).json()).url, 'https://billing.stripe.com/p/session/1');
  assert.equal(new URLSearchParams(sent.at(-1).options.body).get('customer'), 'cus_1');

  subscriptions.sub_1 = { ...subscriptions.sub_1, status: 'active', cancel_at_period_end: true };
  await hook(env, event('evt_2', 'customer.subscription.updated', { id: 'sub_1', customer: 'cus_1', status: 'active' }));
  assert.equal((await (await call(env, 'GET', '/v1/billing', { token })).json()).cancel_at_period_end, true);
  await hook(env, event('evt_3', 'customer.subscription.deleted', { id: 'sub_1', customer: 'cus_1', status: 'canceled', items: { data: [{ current_period_end: PERIOD_END }] } }));
  const after = await (await call(env, 'GET', '/v1/billing', { token })).json();
  assert.deepEqual([after.plan, after.limits.api_daily], ['free', 2]);
  assert.equal((await (await ask()).json()).error.code, 'daily_limit_reached');
});

test('plans: paid statuses only, and not long after the period ended', () => {
  const now = Date.now(), future = Math.floor(now / 1000) + 3600, past = Math.floor(now / 1000) - 10 * 86400;
  assert.equal(planOf(null), 'free');
  for (const status of ['active', 'trialing', 'past_due']) assert.equal(planOf({ status, period_end: future }, now), 'plus');
  for (const status of ['canceled', 'unpaid', 'incomplete', 'incomplete_expired', 'paused']) assert.equal(planOf({ status, period_end: future }, now), 'free');
  assert.equal(planOf({ status: 'active', period_end: past }, now), 'free');
});
