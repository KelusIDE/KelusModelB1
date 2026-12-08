// Kani Plus: a $5/month Stripe subscription that raises a Kelus account's limits (Kani API requests a day, web lookups a
// day on the site, and a place ahead of free requests in the backend's queue).
//
// Stripe holds the card and the subscription; this Worker only keeps, per Firebase account, the Stripe customer and
// subscription ids and the subscription's status, written by Stripe's webhook (signature checked with
// STRIPE_WEBHOOK_SECRET) and read with every limited request. Secrets: STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET
// (`wrangler secret put`, or api/stripe-setup.sh); the price id is the var STRIPE_PRICE_PLUS.

export const PLANS = {
  free: { name: 'Free', api_daily: 300, web_daily: 30, priority: false },
  plus: { name: 'Kani Plus', api_daily: 5000, web_daily: 500, priority: true, price: '$5/month' },
};
// Stripe keeps retrying a failed renewal for a while (past_due); the account stays Plus until the subscription ends.
const PAID = new Set(['active', 'trialing', 'past_due']);
const STRIPE = 'https://api.stripe.com/v1/';
const TOLERANCE = 300;
const RETURN = 'https://kani.kelus.org/plus/';

export class BillingError extends Error {
  constructor(status, message, code) { super(message); this.status = status; this.code = code; }
}

const numberVar = (value, fallback) => Number.isInteger(Number(value)) && Number(value) > 0 ? Number(value) : fallback;

// The limits for a plan, with the vars (DAILY_REQUESTS, PLUS_DAILY_REQUESTS, ...) able to change the numbers.
export function limits(plan, env = {}) {
  return plan === 'plus'
    ? { ...PLANS.plus, api_daily: numberVar(env.PLUS_DAILY_REQUESTS, PLANS.plus.api_daily), web_daily: numberVar(env.PLUS_DAILY_LOOKUPS, PLANS.plus.web_daily) }
    : { ...PLANS.free, api_daily: numberVar(env.DAILY_REQUESTS, PLANS.free.api_daily), web_daily: numberVar(env.DAILY_LOOKUPS, PLANS.free.web_daily) };
}

export async function planRow(db, uid) {
  return db.prepare('SELECT uid, customer, subscription, status, period_end, cancel_at_period_end FROM plans WHERE uid = ?').bind(uid).first();
}

// 'plus' while the subscription is paid for (or Stripe is still retrying a renewal) and its period has not ended.
export function planOf(row, now = Date.now()) {
  return row && PAID.has(row.status) && (!row.period_end || row.period_end * 1000 > now - 3 * 86400000) ? 'plus' : 'free';
}

async function stripe(env, path, form, { idempotency } = {}) {
  if (!env.STRIPE_SECRET_KEY) throw new BillingError(503, 'Payments are not set up yet. Try again later.', 'billing_unavailable');
  const response = await fetch(STRIPE + path, {
    method: form ? 'POST' : 'GET',
    headers: { Authorization: `Bearer ${env.STRIPE_SECRET_KEY}`, ...(form && { 'Content-Type': 'application/x-www-form-urlencoded' }),
      ...(idempotency && { 'Idempotency-Key': idempotency }) },
    body: form ? new URLSearchParams(form).toString() : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    console.error(JSON.stringify({ event: 'stripe_error', path: path.split('?')[0], status: response.status, type: data?.error?.type || null }));
    throw new BillingError(502, 'The payment service did not answer. Try again in a minute.', 'billing_failed');
  }
  return data;
}

// GET /v1/billing: the account's plan, its limits and what it used today.
export async function billingStatus(env, user, usage) {
  const row = await planRow(env.DB, user.uid), plan = planOf(row);
  return { plan, status: row?.status || null, renews_at: row?.period_end ? new Date(row.period_end * 1000).toISOString() : null,
    cancel_at_period_end: Boolean(row?.cancel_at_period_end), limits: limits(plan, env), today: usage,
    can_upgrade: plan === 'free' && Boolean(env.STRIPE_PRICE_PLUS), can_manage: Boolean(row?.customer) };
}

// POST /v1/billing/checkout: a Stripe Checkout page for Kani Plus.
export async function checkout(env, user) {
  if (!env.STRIPE_PRICE_PLUS) throw new BillingError(503, 'Payments are not set up yet. Try again later.', 'billing_unavailable');
  const row = await planRow(env.DB, user.uid);
  if (planOf(row) === 'plus') throw new BillingError(409, 'This account already has Kani Plus. Use "Manage billing" to change it.', 'already_plus');
  const form = {
    mode: 'subscription', 'line_items[0][price]': env.STRIPE_PRICE_PLUS, 'line_items[0][quantity]': '1',
    client_reference_id: user.uid, 'metadata[uid]': user.uid, 'subscription_data[metadata][uid]': user.uid,
    allow_promotion_codes: 'true', success_url: RETURN + '?done=1', cancel_url: RETURN,
  };
  if (row?.customer) form.customer = row.customer;
  else if (user.email) form.customer_email = user.email;
  // One checkout page per account per ten minutes, so double clicks reuse it.
  const session = await stripe(env, 'checkout/sessions', form, { idempotency: `checkout-${user.uid}-${Math.floor(Date.now() / 600000)}` });
  return { url: session.url };
}

// POST /v1/billing/portal: Stripe's page to cancel, change the card or download invoices.
export async function portal(env, user) {
  const row = await planRow(env.DB, user.uid);
  if (!row?.customer) throw new BillingError(404, 'This account has no billing yet.', 'no_billing');
  const session = await stripe(env, 'billing_portal/sessions', { customer: row.customer, return_url: RETURN,
    ...(env.STRIPE_PORTAL_CONFIG && { configuration: env.STRIPE_PORTAL_CONFIG }) });
  return { url: session.url };
}

const hex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');

// Stripe-Signature: "t=<seconds>,v1=<hex HMAC-SHA256 of "<t>.<raw body>">" (several v1 while a secret is rolled).
export async function verifySignature(payload, header, secret, now = Date.now()) {
  if (!secret || !header) return false;
  const parts = header.split(',').map(p => p.split('=')), t = parts.find(([k]) => k === 't')?.[1];
  const signatures = parts.filter(([k]) => k === 'v1').map(([, v]) => v);
  if (!/^\d+$/.test(t || '') || !signatures.length || Math.abs(now / 1000 - Number(t)) > TOLERANCE) return false;
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const expected = hex(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${t}.${payload}`)));
  // Compare digests of both, so the time taken does not depend on where they differ.
  const digest = async text => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)));
  const want = await digest(expected);
  for (const given of signatures) if (await digest(given) === want) return true;
  return false;
}

const periodEnd = subscription => subscription.current_period_end ?? subscription.items?.data?.[0]?.current_period_end ?? null;

async function saveSubscription(env, uid, subscription) {
  await env.DB.prepare(`INSERT INTO plans (uid, customer, subscription, status, period_end, cancel_at_period_end, updated)
      VALUES (?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT (uid) DO UPDATE SET customer = excluded.customer, subscription = excluded.subscription, status = excluded.status,
        period_end = excluded.period_end, cancel_at_period_end = excluded.cancel_at_period_end, updated = excluded.updated`)
    .bind(uid, String(subscription.customer), subscription.id, subscription.status, periodEnd(subscription),
      subscription.cancel_at_period_end ? 1 : 0, Date.now()).run();
}

// POST /v1/billing/webhook from Stripe.
export async function webhook(request, env) {
  const payload = await request.text();
  if (!await verifySignature(payload, request.headers.get('Stripe-Signature'), env.STRIPE_WEBHOOK_SECRET))
    throw new BillingError(400, 'Bad signature.', 'bad_signature');
  const event = JSON.parse(payload);
  const fresh = await env.DB.prepare('INSERT INTO stripe_events (id, type, received) VALUES (?, ?, ?) ON CONFLICT (id) DO NOTHING')
    .bind(String(event.id), String(event.type), Date.now()).run();
  if (!fresh.meta.changes) return { received: true, duplicate: true };
  const object = event.data?.object || {};
  if (event.type === 'checkout.session.completed' && object.mode === 'subscription' && object.subscription) {
    const uid = object.client_reference_id || object.metadata?.uid;
    if (uid) await saveSubscription(env, uid, await stripe(env, `subscriptions/${encodeURIComponent(object.subscription)}`));
  } else if (event.type.startsWith('customer.subscription.')) {
    const known = await env.DB.prepare('SELECT uid FROM plans WHERE customer = ? OR subscription = ?').bind(String(object.customer), String(object.id)).first();
    const uid = object.metadata?.uid || known?.uid;
    if (uid) {
      // Events can arrive out of order: read the subscription as it is now rather than trusting this copy.
      const current = event.type === 'customer.subscription.deleted' ? object : await stripe(env, `subscriptions/${encodeURIComponent(object.id)}`);
      await saveSubscription(env, uid, current);
    }
  }
  console.log(JSON.stringify({ event: 'stripe_webhook', type: event.type }));
  return { received: true };
}
