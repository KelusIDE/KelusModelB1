import { HttpError, nonce, digest, now, snowflake, body, boundedText, checkTurnstile, firebaseUser, checkDiscordSignature } from './security.js';
import { botApi, botInteraction, D1Store } from './bot.js';

const COOKIE = '__Host-kelus_discord';
const json = (value, status = 200) => Response.json(value, { status, headers: { 'Cache-Control': 'no-store' } });
const redirect = path => new Response(null, { status: 303, headers: { Location: path, 'Cache-Control': 'no-store' } });
const ready = env => Boolean(env.DB && env.TURNSTILE_SITEKEY && env.TURNSTILE_SECRET && env.DISCORD_CLIENT_SECRET && env.DISCORD_BOT_TOKEN && snowflake(env.DISCORD_CLIENT_ID) && snowflake(env.DISCORD_GUILD_ID) && snowflake(env.DISCORD_ROLE_ID));
const cookieValue = request => request.headers.get('Cookie')?.split(';').map(x => x.trim()).find(x => x.startsWith(COOKIE + '='))?.slice(COOKIE.length + 1);

async function session(request, env, uid) {
  const raw = cookieValue(request);
  if (!raw || !/^[\w-]{43}$/.test(raw)) throw new HttpError(401, 'Connect your Discord account to continue.');
  const row = await env.DB.prepare('SELECT * FROM verification_sessions WHERE id = ? AND uid = ? AND expires > ?').bind(await digest(raw), uid, now()).first();
  if (!row) throw new HttpError(401, 'Your verification session expired. Connect Discord again.');
  return row;
}

async function discordFetch(path, options, fetcher) {
  const response = await fetcher('https://discord.com/api/v10' + path, { ...options, signal: AbortSignal.timeout(10000) });
  if (response.status === 429) throw new HttpError(429, 'Discord is busy. Wait a minute and try again.');
  if (response.status === 404) throw new HttpError(409, 'Join the Kelus Discord server first, then try again.');
  if (response.status === 403) throw new HttpError(503, 'The bot needs permission to assign the verified role. Please contact a moderator.');
  if (!response.ok) throw new HttpError(502, 'Discord could not complete verification. Please try again.');
  return response;
}

async function callback(request, env, fetcher) {
  const url = new URL(request.url), raw = cookieValue(request), state = url.searchParams.get('state');
  if (!raw || !/^[\w-]{43}$/.test(raw) || !state || !/^[\w-]{43}$/.test(state)) return redirect('/?error=session');
  const row = await env.DB.prepare('UPDATE verification_sessions SET state_hash = NULL WHERE id = ? AND state_hash = ? AND expires > ? RETURNING *')
    .bind(await digest(raw), await digest(state), now()).first();
  if (!row) return redirect('/?error=session');
  if (url.searchParams.has('error')) return redirect('/?error=cancelled');
  if (url.searchParams.has('iss') && url.searchParams.get('iss') !== 'https://discord.com') return redirect('/?error=session');
  const code = url.searchParams.get('code');
  if (!code || code.length > 2048) return redirect('/?error=session');
  try {
    const response = await fetcher('https://discord.com/api/oauth2/token', {
      method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, signal: AbortSignal.timeout(10000),
      body: new URLSearchParams({ client_id: env.DISCORD_CLIENT_ID, client_secret: env.DISCORD_CLIENT_SECRET, grant_type: 'authorization_code', code, redirect_uri: env.APP_ORIGIN + '/oauth/discord/callback', code_verifier: row.verifier })
    });
    if (!response.ok) throw new Error();
    const token = await response.json();
    if (typeof token.access_token !== 'string' || !token.access_token || !(token.scope || '').split(' ').includes('identify')) throw new Error();
    const me = await discordFetch('/users/@me', { headers: { Authorization: 'Bearer ' + token.access_token } }, fetcher);
    const user = await me.json();
    if (!snowflake(user.id) || user.bot) throw new Error();
    await env.DB.prepare('UPDATE verification_sessions SET discord_id = ?, discord_name = ?, verifier = NULL WHERE id = ?')
      .bind(user.id, String(user.global_name || user.username || 'Discord member').slice(0, 80), row.id).run();
    return redirect('/?connected=1');
  } catch { return redirect('/?error=discord'); }
}

async function interaction(request, env, fetcher) {
  const raw = await boundedText(request, 65536);
  if (!await checkDiscordSignature(request, raw, env.DISCORD_PUBLIC_KEY)) throw new HttpError(401, 'Invalid Discord signature.');
  let data;
  try { data = JSON.parse(raw); } catch { throw new HttpError(400, 'Invalid interaction.'); }
  if (data.type === 1) return json({ type: 1 });
  if (data.application_id !== env.DISCORD_CLIENT_ID || data.guild_id !== env.DISCORD_GUILD_ID || !snowflake(data.member?.user?.id)) throw new HttpError(403, 'This bot is only for the Kelus server.');
  if (data.type === 2 && data.data?.name !== 'verify') return json(await botInteraction(data, env, fetcher));
  if (data.type === 3 && String(data.data?.custom_id || '').startsWith('trivia:')) return json(await botInteraction(data, env, fetcher));
  if (data.type !== 2) throw new HttpError(400, 'Unknown interaction.');
  return json({ type: 4, data: {
    flags: 64, content: 'Verify your Kelus account in your browser to unlock the server.', allowed_mentions: { parse: [] },
    components: [{ type: 1, components: [{ type: 2, style: 5, label: 'Verify with Kelus', url: env.APP_ORIGIN }] }]
  } });
}

export function createWorker({ authenticate = firebaseUser, fetcher = (...args) => fetch(...args) } = {}) {
  return {
    async fetch(request, env) {
      const url = new URL(request.url);
      try {
        let response;
        if (request.method === 'POST' && url.pathname === '/interactions') response = await interaction(request, env, fetcher);
        else if (url.pathname.startsWith('/bot/')) response = await botApi(request, env, url, fetcher);
        else if (request.method === 'GET' && url.pathname === '/api/config') response = json({
          ready: ready(env), sitekey: env.TURNSTILE_SITEKEY || '', guildId: env.DISCORD_GUILD_ID || '',
          firebase: { apiKey: 'AIzaSyBakQH8Zk7_Wkh-r7fqEW6FEjqLb-hQfdI', authDomain: 'kelus-ide.firebaseapp.com', projectId: 'kelus-ide' }
        });
        else if (request.method === 'GET' && url.pathname === '/oauth/discord/callback') {
          if (!ready(env)) throw new HttpError(503, 'Verification is being set up. Please check back soon.');
          response = await callback(request, env, fetcher);
        } else if (url.pathname.startsWith('/api/')) {
          if (request.method !== 'POST') throw new HttpError(405, 'Use POST.');
          if (request.headers.get('Origin') !== env.APP_ORIGIN) throw new HttpError(403, 'Open verification on the Kelus website.');
          if (!['/api/connect', '/api/session', '/api/verify', '/api/disconnect'].includes(url.pathname)) throw new HttpError(404, 'Not found.');
          const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
          if (!env.LIMITER || !(await env.LIMITER.limit({ key: 'ip:' + ip })).success) throw new HttpError(429, 'Too many requests. Please wait a minute.');
          const user = await authenticate(request, fetcher);
          if (!ready(env)) throw new HttpError(503, 'Verification is being set up. Please check back soon.');
          if (url.pathname === '/api/connect') {
            await body(request);
            const raw = nonce(), state = nonce(), verifier = nonce();
            const id = await digest(raw);
            const previous = cookieValue(request);
            if (previous && /^[\w-]{43}$/.test(previous)) await env.DB.prepare('DELETE FROM verification_sessions WHERE id = ? AND uid = ?').bind(await digest(previous), user.uid).run();
            await env.DB.prepare('INSERT INTO verification_sessions (id, uid, state_hash, verifier, expires) VALUES (?, ?, ?, ?, ?)')
              .bind(id, user.uid, await digest(state), verifier, now() + 900).run();
            const oauth = new URL('https://discord.com/oauth2/authorize');
            oauth.search = new URLSearchParams({ client_id: env.DISCORD_CLIENT_ID, redirect_uri: env.APP_ORIGIN + '/oauth/discord/callback', response_type: 'code', scope: 'identify', state, prompt: 'consent', code_challenge: await digest(verifier), code_challenge_method: 'S256' }).toString();
            response = json({ url: oauth.href });
            response.headers.set('Set-Cookie', `${COOKIE}=${raw}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=900`);
          } else if (url.pathname === '/api/disconnect') {
            const raw = cookieValue(request);
            if (raw && /^[\w-]{43}$/.test(raw)) await env.DB.prepare('DELETE FROM verification_sessions WHERE id = ? AND uid = ?').bind(await digest(raw), user.uid).run();
            response = json({ disconnected: true });
            response.headers.set('Set-Cookie', `${COOKIE}=; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=0`);
          } else {
            const s = await session(request, env, user.uid);
            if (url.pathname === '/api/session') response = json({ discord: s.discord_id ? { id: s.discord_id, name: s.discord_name } : null, verified: s.status === 'verified', expires: s.expires });
            else {
              const input = await body(request);
              if (!s.discord_id) throw new HttpError(409, 'Connect Discord first.');
              await checkTurnstile(input.token, env, ip, fetcher);
              const claimed = await env.DB.prepare("UPDATE verification_sessions SET status = 'verifying' WHERE id = ? AND status = 'pending' AND expires > ? RETURNING id").bind(s.id, now()).first();
              if (!claimed) throw new HttpError(409, 'This session is complete or already in progress. Refresh the page.');
              try {
                const link = await env.DB.prepare('INSERT INTO account_links (uid, discord_id, guild_id) VALUES (?, ?, ?) ON CONFLICT(uid) DO UPDATE SET guild_id = excluded.guild_id WHERE account_links.discord_id = excluded.discord_id RETURNING uid')
                  .bind(user.uid, s.discord_id, env.DISCORD_GUILD_ID).first();
                if (!link) throw new HttpError(409, 'This Kelus account is already linked to a different Discord account. Contact a moderator.');
                await discordFetch(`/guilds/${env.DISCORD_GUILD_ID}/members/${s.discord_id}/roles/${env.DISCORD_ROLE_ID}`, {
                  method: 'PUT', headers: { Authorization: 'Bot ' + env.DISCORD_BOT_TOKEN, 'X-Audit-Log-Reason': 'Kelus account and human verification' }
                }, fetcher);
                await env.DB.batch([
                  env.DB.prepare('UPDATE account_links SET verified_at = ? WHERE uid = ?').bind(now(), user.uid),
                  env.DB.prepare("UPDATE verification_sessions SET status = 'verified' WHERE id = ?").bind(s.id)
                ]);
                response = json({ verified: true, guildId: env.DISCORD_GUILD_ID });
              } catch (error) {
                await env.DB.prepare("UPDATE verification_sessions SET status = 'pending' WHERE id = ?").bind(s.id).run();
                if (String(error.message).includes('UNIQUE constraint')) throw new HttpError(409, 'This Discord account is already linked to a different Kelus account. Contact a moderator.');
                throw error;
              }
            }
          }
        } else if (url.pathname === '/interactions' || url.pathname.startsWith('/oauth/')) throw new HttpError(405, 'Unsupported request.');
        else if (request.method === 'GET' || request.method === 'HEAD') response = await env.ASSETS.fetch(request);
        else throw new HttpError(405, 'Unsupported request.');
        return secure(response);
      } catch (error) {
        return secure(json({ error: error instanceof HttpError ? error.message : 'Verification is temporarily unavailable. Please try again.' }, error instanceof HttpError ? error.status : 503));
      }
    },
    async scheduled(_event, env) {
      await env.DB.prepare('DELETE FROM verification_sessions WHERE expires <= ?').bind(now()).run();
      await new D1Store(env.DB).forgetTrivia(Date.now() - 2 * 86400_000);
    }
  };
}

function secure(response) {
  const result = new Response(response.body, response);
  result.headers.set('X-Content-Type-Options', 'nosniff');
  result.headers.set('Referrer-Policy', 'no-referrer');
  result.headers.set('X-Frame-Options', 'DENY');
  result.headers.set('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
  result.headers.set('Content-Security-Policy', "default-src 'self'; script-src 'self' https://challenges.cloudflare.com https://apis.google.com https://static.cloudflareinsights.com; style-src 'self'; img-src 'self' data:; connect-src 'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com https://www.googleapis.com https://kelus-ide.firebaseapp.com https://challenges.cloudflare.com https://cloudflareinsights.com; frame-src https://challenges.cloudflare.com https://kelus-ide.firebaseapp.com; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'");
  if (result.headers.get('Content-Type')?.includes('text/html')) result.headers.set('Cache-Control', 'no-store');
  return result;
}

export default createWorker();
