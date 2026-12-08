// Web lookups (search, places, weather) go through the search Worker, which counts them per day: 10 for visitors, 30 for
// a signed-in Kelus account, 500 with Kani Plus (search-worker/src/lookups.js). The app hands this module a way to get
// the signed-in account's Firebase ID token; each lookup then carries it so the account's allowance is used.
let tokenGetter = null;
let last = null;

export function setLookupToken(getter) { tokenGetter = typeof getter === 'function' ? getter : null; }

export async function lookupHeaders() {
  try {
    const token = tokenGetter && await tokenGetter();
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch { return {}; }
}

// Remember what the Worker said about today's allowance (X-Lookups-* headers), for the account panel.
export function noteLookups(response) {
  const used = Number(response?.headers?.get?.('X-Lookups-Used')), limit = Number(response?.headers?.get?.('X-Lookups-Limit'));
  if (Number.isFinite(used) && Number.isFinite(limit) && limit > 0) last = { used, limit, plan: response.headers.get('X-Lookups-Plan') || 'visitor', at: Date.now() };
  return response;
}

export function lookupsToday() {
  return last && new Date(last.at).toISOString().slice(0, 10) === new Date().toISOString().slice(0, 10) ? last : null;
}
