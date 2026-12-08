// Daily web lookups (search, places, weather) per person, since each one costs Kelus Corp. money upstream.
//
// A signed-in Kelus account (Firebase ID token in "Authorization: Bearer") gets its plan's allowance: Free 30 a day,
// Kani Plus 500 (api/gateway/src/billing.js, plans in the shared D1 database kani-api). A visitor who is not signed in
// gets ANON_DAILY_LOOKUPS (10) per IP address; the address is stored only as a keyed hash that changes every day.
// Counts live in kani-api's web_usage table, which the gateway reads for the account page.
import { verifyIdToken } from '../../api/gateway/src/firebase.js';
import { limits, planOf, planRow } from '../../api/gateway/src/billing.js';

export const UPGRADE = 'https://kani.kelus.org/plus/';
const day = (offset = 0) => new Date(Date.now() - offset * 86400000).toISOString().slice(0, 10);
const numberVar = (value, fallback) => Number.isInteger(Number(value)) && Number(value) > 0 ? Number(value) : fallback;
const hex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');

async function visitorKey(ip, env) {
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(env.LOOKUP_SALT || 'kani-web-lookups'), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return hex(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${ip}|${day()}`))).slice(0, 32);
}

// Who is asking, their plan and allowance. A bad or expired token (or Google's keys being unreachable) counts as a
// visitor rather than failing the lookup.
export async function who(request, env) {
  const header = request.headers.get('Authorization') || '';
  if (header.startsWith('Bearer ')) {
    try {
      const user = await verifyIdToken(header.slice(7).trim(), env.FIREBASE_PROJECT || 'kelus-ide');
      const plan = planOf(await planRow(env.DB, user.uid));
      return { key: 'user:' + user.uid, plan, limit: limits(plan, env).web_daily };
    } catch { /* counted as a visitor */ }
  }
  const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
  return { key: 'ip:' + await visitorKey(ip, env), plan: 'visitor', limit: numberVar(env.ANON_DAILY_LOOKUPS, 10) };
}

// Counts one lookup if the allowance has room. Without the DB binding (tests, local runs) nothing is counted.
export async function countLookup(request, env, ctx) {
  if (!env.DB) return null;
  const asker = await who(request, env);
  const row = await env.DB.prepare('INSERT INTO web_usage (who, day, lookups) VALUES (?, ?, 1) ON CONFLICT (who, day) DO UPDATE SET lookups = lookups + 1 WHERE lookups < ? RETURNING lookups')
    .bind(asker.key, day(), asker.limit).first();
  if (Math.random() < 0.01) ctx?.waitUntil?.(env.DB.prepare('DELETE FROM web_usage WHERE day < ?').bind(day(3)).run());
  return { ...asker, used: row ? row.lookups : asker.limit, allowed: Boolean(row) };
}

export function limitMessage(quota, env) {
  const free = limits('free', env).web_daily, plus = limits('plus', env).web_daily;
  if (quota.plan === 'visitor') return `You used today's ${quota.limit} web lookups for visitors. Sign in for ${free} a day, or get Kani Plus for ${plus}: ${UPGRADE}`;
  if (quota.plan === 'free') return `You used today's ${quota.limit} web lookups. Kani Plus gives ${plus} a day for $5/month: ${UPGRADE} (or wait for 00:00 UTC).`;
  return `You used today's ${quota.limit} web lookups. More at 00:00 UTC.`;
}

export function quotaHeaders(quota) {
  return quota ? { 'X-Lookups-Used': String(quota.used), 'X-Lookups-Limit': String(quota.limit), 'X-Lookups-Plan': quota.plan,
    'Access-Control-Expose-Headers': 'X-Lookups-Used, X-Lookups-Limit, X-Lookups-Plan' } : {};
}
