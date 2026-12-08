import { importPKCS8, SignJWT } from 'jose';
import { AuthError, verifyIdToken } from './firebase.js';

const OAUTH = 'https://oauth2.googleapis.com/token';
const SCOPE = 'https://www.googleapis.com/auth/identitytoolkit';
const RESEND = 'https://api.resend.com/emails';
const ORIGINS = new Set(['https://kani.kelus.org', 'https://ide.kelus.org', 'https://kelus.org', 'https://www.kelus.org', 'https://deck.kelus.org', 'https://kelus-b1.pages.dev', 'https://kelus-ide.pages.dev', 'https://kelus-b1.web.app', 'https://kelus-b1.firebaseapp.com']);
const CODE_LIFETIME = 10 * 60 * 1000, CODE_TRIES = 5;
export class EmailError extends Error {
  constructor(status, message, code, headers = {}) { super(message); this.status = status; this.code = code; this.headers = headers; }
}
const reply = (status, data) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
const fail = () => new EmailError(503, 'Account email is temporarily unavailable. Please try again later.', 'email_unavailable');
const accepted = () => reply(202, { message: 'If that email has a Kelus account, a reset link is on its way.' });
const hash = async value => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)))].map(n => n.toString(16).padStart(2, '0')).join('');
const validEmail = email => typeof email === 'string' && email.length <= 254 && !/[\s\u0000-\u001f\u007f]/.test(email) && /^[^@]+@[^@]+\.[^@]+$/.test(email);
const emulated = (request, env) => env.FIREBASE_AUTH_EMULATOR === 'true' && ['localhost', '127.0.0.1'].includes(new URL(request.url).hostname);
export const emailReady = (env, emulator = false) => env.EMAIL_ENABLED === 'true' && Boolean(env.RESEND_API_KEY && (emulator || env.FIREBASE_SERVICE_ACCOUNT) && validEmail(env.EMAIL_FROM_ADDRESS));

export async function boundedJson(response, limit = 32768) {
  if (!response.body) throw new EmailError(400, 'A JSON body is required.', 'invalid_json');
  const reader = response.body.getReader(), chunks = [];
  let length = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    length += value.length;
    if (length > limit) { await reader.cancel(); throw new EmailError(413, 'The request is too large.', 'request_too_large'); }
    chunks.push(value);
  }
  const bytes = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  try { return JSON.parse(new TextDecoder().decode(bytes)); }
  catch { throw new EmailError(400, 'A valid JSON body is required.', 'invalid_json'); }
}

async function consume(env, key, limit, cooldown = 0) {
  const now = Date.now(), day = new Date(now).toISOString().slice(0, 10);
  return Boolean(await env.DB.prepare('INSERT INTO auth_email_limits (key, day, requests, last_sent) VALUES (?, ?, 1, ?) ON CONFLICT (key, day) DO UPDATE SET requests = requests + 1, last_sent = excluded.last_sent WHERE requests < ? AND last_sent <= ? RETURNING requests')
    .bind(key, day, now, limit, now - cooldown).first());
}

/** Calls Firebase's admin API with the service account (on the Auth emulator: as its owner). */
async function admin(env, emulator, method, body, fetcher) {
  const project = env.FIREBASE_PROJECT || 'kelus-ide';
  let bearer = 'owner', base = 'http://127.0.0.1:9099/identitytoolkit.googleapis.com';
  if (!emulator) {
    base = 'https://identitytoolkit.googleapis.com';
    let credentials;
    try { credentials = JSON.parse(env.FIREBASE_SERVICE_ACCOUNT); } catch { throw fail(); }
    if (credentials.project_id !== project || !/^[^\s@]+@[^\s@]+\.gserviceaccount\.com$/.test(credentials.client_email || '') || typeof credentials.private_key !== 'string') throw fail();
    const key = await importPKCS8(credentials.private_key, 'RS256');
    const assertion = await new SignJWT({ scope: SCOPE }).setProtectedHeader({ alg: 'RS256', typ: 'JWT' })
      .setIssuer(credentials.client_email).setAudience(OAUTH).setIssuedAt().setExpirationTime('5m').sign(key);
    const tokenResponse = await fetcher(OAUTH, { method: 'POST', signal: AbortSignal.timeout(15000),
      body: new URLSearchParams({ grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer', assertion }) });
    if (!tokenResponse.ok) { await tokenResponse.body?.cancel(); throw fail(); }
    const token = await boundedJson(tokenResponse);
    if (typeof token.access_token !== 'string' || !token.access_token) throw fail();
    bearer = token.access_token;
  }
  return fetcher(`${base}/v1/projects/${encodeURIComponent(project)}/accounts:${method}`, {
    method: 'POST', signal: AbortSignal.timeout(15000), headers: { Authorization: `Bearer ${bearer}`, 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}

const escape = value => String(value).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
const page = (title, body, note) => `<div style="background:#f5f3ed;padding:32px 16px;font-family:-apple-system,'Segoe UI',Roboto,Arial,sans-serif;color:#222822"><div style="max-width:480px;margin:0 auto;background:#fdfcf8;border:1px solid #e6e5dd;border-radius:14px;padding:32px"><div style="font-size:13px;font-weight:700;letter-spacing:.14em;color:#2c4fe6">KELUS</div><h1 style="font-size:22px;font-weight:600;line-height:1.3;margin:18px 0 10px">${title}</h1>${body}<p style="font-size:12px;line-height:1.6;color:#73786e;margin:24px 0 0">${note}</p></div></div>`;

export function codeEmail(code) {
  const note = 'If you did not ask for this, you can ignore this email. Nobody at Kelus will ever ask you for this code.';
  return { subject: `${code} is your Kelus code`,
    text: `Your Kelus code is ${code}\n\nEnter it to verify your Kelus account. It works for 10 minutes.\n\nYour Kelus account is one sign-in for Kani, the Kelus IDE and everything else we make.\n\n${note}`,
    html: page('Verify your Kelus account', `<p style="font-size:14px;line-height:1.6;margin:0 0 20px">Enter this code to finish. It works for 10 minutes.</p><div style="font:600 32px/1 ui-monospace,Menlo,Consolas,monospace;letter-spacing:.3em;text-align:center;background:#eeeee7;border-radius:10px;padding:18px 0 18px .3em">${escape(code)}</div><p style="font-size:14px;line-height:1.6;margin:20px 0 0">Your Kelus account is one sign-in for Kani, the Kelus IDE and everything else we make.</p>`, note) };
}

export function resetEmail(link) {
  const note = 'If you did not ask for this, you can ignore this email and your password will stay the same.';
  return { subject: 'Reset your Kelus password',
    text: `Reset your Kelus password\n\nOpen this link to choose a new password for your Kelus account:\n${link}\n\n${note}`,
    html: page('Reset your Kelus password', `<p style="font-size:14px;line-height:1.6;margin:0 0 20px">Choose a new password for your Kelus account. It is one sign-in for Kani, the Kelus IDE and everything else we make.</p><a href="${escape(link)}" style="display:inline-block;background:#2c4fe6;color:#fff;font-weight:600;font-size:14px;text-decoration:none;border-radius:9px;padding:12px 20px">Reset password</a>`, note) };
}

export async function deliver(env, emulator, email, template, fetcher = fetch) {
  const url = emulator && env.RESEND_TEST_URL ? env.RESEND_TEST_URL : RESEND;
  const response = await fetcher(url, { method: 'POST', signal: AbortSignal.timeout(15000),
    headers: { Authorization: `Bearer ${env.RESEND_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ from: `${env.EMAIL_FROM_NAME || 'Kelus'} <${env.EMAIL_FROM_ADDRESS}>`, to: [email], subject: template.subject, html: template.html, text: template.text }) });
  if (!response.ok) {
    // Resend's reason, never the key or the message: it says at once if the key or the sender is wrong.
    console.error(JSON.stringify({ event: 'resend_rejected', status: response.status, reason: (await response.text()).slice(0, 200) }));
    throw fail();
  }
  await response.body?.cancel();
}

async function sendReset(env, emulator, email, fetcher) {
  const response = await admin(env, emulator, 'sendOobCode', { requestType: 'PASSWORD_RESET', email, returnOobLink: true }, fetcher);
  if (!response.ok) { await response.body?.cancel(); return; }  // No such account: say nothing, so nobody can test which emails have one.
  const { oobLink } = await boundedJson(response);
  let link;
  try { link = new URL(oobLink); } catch { throw fail(); }
  if (!emulator && (link.protocol !== 'https:' || link.pathname !== '/__/auth/action' || !link.searchParams.get('oobCode'))) throw fail();
  await deliver(env, emulator, email, resetEmail(link.href), fetcher);
}

function newCode() {
  // Rejecting the top of the range keeps every code equally likely.
  for (;;) {
    const [value] = crypto.getRandomValues(new Uint32Array(1));
    if (value < 4294000000) return String(value % 1000000).padStart(6, '0');
  }
}

async function codeHash(env, uid, code) {
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(env.RESEND_API_KEY), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const signed = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${uid}:${code}`));
  return [...new Uint8Array(signed)].map(n => n.toString(16).padStart(2, '0')).join('');
}

async function limits(env, request, accountKey) {
  const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
  if (!await consume(env, 'ip:' + await hash(ip), 20)) throw new EmailError(429, 'Too many email requests. Try again tomorrow.', 'email_rate_limited');
  const eligible = await consume(env, accountKey, 8, 60000);
  if (eligible && !await consume(env, 'global', 80)) throw new EmailError(429, 'Kelus email is busy. Please try again later.', 'email_rate_limited');
  return eligible;
}

async function sendCode(env, emulator, user, request, fetcher) {
  if (!await limits(env, request, 'uid:' + await hash(user.uid))) throw new EmailError(429, 'Wait a minute before asking for another code.', 'email_rate_limited', { 'Retry-After': '60' });
  const code = newCode();
  await env.DB.prepare('INSERT INTO auth_email_codes (uid, email, hash, expires, attempts) VALUES (?, ?, ?, ?, 0) ON CONFLICT (uid) DO UPDATE SET email = excluded.email, hash = excluded.hash, expires = excluded.expires, attempts = 0')
    .bind(user.uid, user.email, await codeHash(env, user.uid, code), Date.now() + CODE_LIFETIME).run();
  await deliver(env, emulator, user.email, codeEmail(code), fetcher);
  return reply(202, { message: `We sent a code to ${user.email}.` });
}

async function checkCode(env, emulator, user, code, fetcher) {
  if (typeof code !== 'string' || !/^\d{6}$/.test(code)) throw new EmailError(400, 'Enter the 6-digit code.', 'invalid_code');
  // Counts the try before comparing, so parallel guesses cannot get past the limit.
  const row = await env.DB.prepare('UPDATE auth_email_codes SET attempts = attempts + 1 WHERE uid = ? AND email = ? AND attempts < ? AND expires > ? RETURNING hash, attempts')
    .bind(user.uid, user.email, CODE_TRIES, Date.now()).first();
  if (!row) throw new EmailError(400, 'That code has expired. Ask for a new one.', 'code_expired');
  if (row.hash !== await codeHash(env, user.uid, code)) {
    const left = CODE_TRIES - row.attempts;
    throw new EmailError(400, left ? `That code is not right. ${left} ${left === 1 ? 'try' : 'tries'} left.` : 'That code is not right. Ask for a new one.', left ? 'wrong_code' : 'code_expired');
  }
  const response = await admin(env, emulator, 'update', { localId: user.uid, emailVerified: true }, fetcher);
  if (!response.ok) { await response.body?.cancel(); throw fail(); }
  await response.body?.cancel();
  await env.DB.prepare('DELETE FROM auth_email_codes WHERE uid = ?').bind(user.uid).run();
  return reply(200, { verified: true });
}

export async function authEmail(request, env, ctx, path, fetcher = fetch) {
  const emulator = emulated(request, env);
  if (request.method === 'GET' && path === '/v1/auth/email/status') return reply(200, { enabled: emailReady(env, emulator) });
  if (request.method !== 'POST' || !['/v1/auth/email/code', '/v1/auth/email/code/check', '/v1/auth/email/reset'].includes(path)) throw new EmailError(404, 'Not found.', 'not_found');
  const origin = request.headers.get('Origin');
  if (!origin || !(ORIGINS.has(origin) || (emulator && origin === env.DEV_ORIGIN))) throw new EmailError(403, 'This email request is not allowed.', 'origin_not_allowed');
  if (!emailReady(env, emulator)) throw fail();
  if (!request.headers.get('Content-Type')?.toLowerCase().startsWith('application/json')) throw new EmailError(415, 'Use a JSON request.', 'invalid_content_type');
  const body = await boundedJson(request, 4096);
  ctx.waitUntil(Promise.all([env.DB.prepare('DELETE FROM auth_email_limits WHERE day < ?').bind(new Date().toISOString().slice(0, 10)).run(),
    env.DB.prepare('DELETE FROM auth_email_codes WHERE expires < ?').bind(Date.now()).run()]));
  if (path === '/v1/auth/email/reset') {
    if (!validEmail(body?.email)) throw new EmailError(400, 'Enter a valid email address.', 'invalid_email');
    const email = body.email.toLowerCase();
    if (await limits(env, request, 'email:' + await hash(email)))
      ctx.waitUntil(sendReset(env, emulator, email, fetcher).catch(() => console.error(JSON.stringify({ event: 'auth_email_failed', kind: 'reset' }))));
    return accepted();
  }
  const header = request.headers.get('Authorization') || '';
  if (!header.startsWith('Bearer ')) throw new EmailError(401, 'Sign in to your Kelus account first.', 'sign_in_required');
  let user;
  try { user = await verifyIdToken(header.slice(7), env.FIREBASE_PROJECT || 'kelus-ide', { unsigned: emulator }); }
  catch (error) { if (error instanceof AuthError) throw new EmailError(401, 'Sign in again to verify your email.', 'sign_in_required'); throw error; }
  if (user.verified) return reply(200, { verified: true });
  if (!validEmail(user.email)) throw new EmailError(400, 'This account has no email address to verify.', 'invalid_email');
  return path.endsWith('/check') ? checkCode(env, emulator, user, body?.code, fetcher) : sendCode(env, emulator, user, request, fetcher);
}
