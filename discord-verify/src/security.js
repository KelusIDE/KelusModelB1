export class HttpError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

const encode = new TextEncoder();
export const base64url = bytes => btoa(String.fromCharCode(...new Uint8Array(bytes))).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '');
export const nonce = () => base64url(crypto.getRandomValues(new Uint8Array(32)));
export const digest = async value => base64url(await crypto.subtle.digest('SHA-256', encode.encode(value)));
export const now = () => Math.floor(Date.now() / 1000);
export const snowflake = value => typeof value === 'string' && /^\d{17,20}$/.test(value);

export async function boundedText(request, limit = 8192) {
  if (Number(request.headers.get('Content-Length')) > limit) throw new HttpError(413, 'Request is too large.');
  if (!request.body) return '';
  const reader = request.body.getReader();
  let size = 0, chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) { await reader.cancel(); throw new HttpError(413, 'Request is too large.'); }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return new TextDecoder().decode(bytes);
}

export async function body(request) {
  if (!request.headers.get('Content-Type')?.startsWith('application/json')) throw new HttpError(415, 'Send JSON.');
  try {
    const result = JSON.parse(await boundedText(request));
    if (!result || typeof result !== 'object' || Array.isArray(result)) throw new Error();
    return result;
  } catch (error) {
    if (error instanceof HttpError) throw error;
    throw new HttpError(400, 'Invalid request.');
  }
}

export async function checkTurnstile(token, env, ip, fetcher = fetch) {
  const hosts = new Set((env.TURNSTILE_HOSTNAMES || '').split(',').map(h => h.trim()).filter(Boolean));
  if (!env.TURNSTILE_SECRET || !hosts.size || typeof token !== 'string' || !token || token.length > 2048) throw new HttpError(403, 'Complete the human check again.');
  if (env.APP_ORIGIN?.startsWith('https:') && [...hosts].some(h => ['localhost', '127.0.0.1'].includes(h))) throw new HttpError(503, 'Verification configuration needs attention.');
  let result;
  try {
    const form = new URLSearchParams({ secret: env.TURNSTILE_SECRET, response: token });
    if (ip) form.set('remoteip', ip);
    const response = await fetcher('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: form, signal: AbortSignal.timeout(10000)
    });
    if (!response.ok) throw new Error();
    result = await response.json();
  } catch { throw new HttpError(403, 'The human check could not be confirmed. Please try again.'); }
  if (result?.success !== true || result.action !== 'discord_verify' || !hosts.has(result.hostname)) throw new HttpError(403, 'Complete the human check again.');
}

const unbase64 = value => Uint8Array.from(atob(value.replaceAll('-', '+').replaceAll('_', '/')), c => c.charCodeAt(0));
let googleKeys;
let keysUntil = 0;

export async function firebaseUser(request, fetcher = fetch) {
  const token = request.headers.get('Authorization')?.match(/^Bearer ([\w.-]+)$/)?.[1];
  if (!token || token.length > 12000) throw new HttpError(401, 'Sign in to your Kelus account.');
  try {
    const parts = token.split('.');
    if (parts.length !== 3) throw new Error();
    const header = JSON.parse(new TextDecoder().decode(unbase64(parts[0])));
    const claims = JSON.parse(new TextDecoder().decode(unbase64(parts[1])));
    if (header.alg !== 'RS256' || typeof header.kid !== 'string') throw new Error();
    if (claims.aud !== 'kelus-ide' || claims.iss !== 'https://securetoken.google.com/kelus-ide') throw new Error();
    if (typeof claims.sub !== 'string' || !claims.sub || claims.sub.length > 128) throw new Error();
    if (![claims.exp, claims.iat, claims.auth_time].every(Number.isFinite)) throw new Error();
    if (claims.exp <= now() || claims.iat > now() + 60 || claims.auth_time > now() + 60 || claims.firebase?.sign_in_provider === 'anonymous') throw new Error();
    if (!googleKeys || keysUntil < Date.now() || !googleKeys.some(k => k.kid === header.kid)) {
      const response = await fetcher('https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com', { signal: AbortSignal.timeout(10000) });
      if (!response.ok) throw new Error();
      googleKeys = (await response.json()).keys;
      keysUntil = Date.now() + 3600000;
    }
    const jwk = googleKeys.find(k => k.kid === header.kid);
    if (!jwk) throw new Error();
    const key = await crypto.subtle.importKey('jwk', jwk, { name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256' }, false, ['verify']);
    if (!await crypto.subtle.verify('RSASSA-PKCS1-v1_5', key, unbase64(parts[2]), encode.encode(parts[0] + '.' + parts[1]))) throw new Error();
    return { uid: claims.sub };
  } catch { throw new HttpError(401, 'Your Kelus sign-in could not be confirmed. Sign in again.'); }
}

export async function checkDiscordSignature(request, raw, publicKey) {
  const signature = request.headers.get('X-Signature-Ed25519');
  const timestamp = request.headers.get('X-Signature-Timestamp');
  if (!/^[a-f0-9]{64}$/i.test(publicKey || '') || !/^[a-f0-9]{128}$/i.test(signature || '') || !/^\d{10}$/.test(timestamp || '') || Math.abs(now() - Number(timestamp)) > 300) return false;
  try {
    const hex = s => Uint8Array.from(s.match(/../g), x => parseInt(x, 16));
    const key = await crypto.subtle.importKey('raw', hex(publicKey), 'Ed25519', false, ['verify']);
    return await crypto.subtle.verify('Ed25519', key, hex(signature), encode.encode(timestamp + raw));
  } catch { return false; }
}
