import { countLookup, limitMessage, quotaHeaders, UPGRADE } from './lookups.js';
















const UPSTREAM = 'https://api.langsearch.com/v1/web-search';
const PLACES_UPSTREAM = 'https://places.googleapis.com/v1/places:searchText';
const MAPBOX_UPSTREAM = 'https://api.mapbox.com/search/searchbox/v1/forward';
const MAPBOX_STATIC = 'https://api.mapbox.com/styles/v1/mapbox/streets-v12/static';
const WIKIPEDIA = 'https://en.wikipedia.org/w/api.php';

const WIKIPEDIA_AGENT = 'KaniPlaces/1.0 (https://kelus-b1.pages.dev; Kelus Corp.)';

const PLACES_FIELDS = 'places.displayName,places.formattedAddress,places.rating,places.userRatingCount,places.googleMapsUri,places.currentOpeningHours,places.priceLevel';
const PRICES = { PRICE_LEVEL_FREE: 'Free', PRICE_LEVEL_INEXPENSIVE: '$', PRICE_LEVEL_MODERATE: '$$', PRICE_LEVEL_EXPENSIVE: '$$$', PRICE_LEVEL_VERY_EXPENSIVE: '$$$$' };
const PLACES = 5;
const CANDIDATES = 10;

const ALLOWED_ORIGINS = new Set(['https://kani.kelus.org', 'https://kelus-b1.pages.dev', 'https://kelus-b1.web.app', 'https://kelus-b1.firebaseapp.com', 'https://localhost', 'capacitor://localhost']);
const MAX_BODY = 2048;
const MAX_QUERY = 300;
const RESULTS = 5;
const MAX_TEXT = 3000;
const MAX_UPSTREAM = 512 * 1024;

function reply(body, status, origin, extra = {}) {
  const headers = { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', ...extra };
  if (origin) Object.assign(headers, { 'Access-Control-Allow-Origin': origin, Vary: 'Origin' });
  return new Response(JSON.stringify(body), { status, headers });
}


async function readLimited(body, limit) {
  const reader = body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      throw new RangeError('too large');
    }
    chunks.push(value);
  }
  return new Blob(chunks).text();
}

function clean(text, limit) {
  return String(text ?? '').replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, '').replace(/\s+/g, ' ').trim().slice(0, limit);
}


function nearPoint(near) {
  if (near === undefined || near === null) return null;
  const lat = Number(near?.lat), lng = Number(near?.lng);
  if (!(Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180)) throw new RangeError('bad location');
  return { latitude: Math.round(lat * 100) / 100, longitude: Math.round(lng * 100) / 100 };
}


const mapsLink = (name, address) => `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent([name, address].filter(Boolean).join(', '))}`;




async function mapbox(query, near, env, origin, { what = '', where = '', self = '' } = {}) {
  const started = Date.now();
  try {
    let around = near, words = query;
    if (!near && what && where) {
      const [area] = await mapboxForward(where, null, env, { types: 'place,locality,neighborhood,district,region,country', limit: '1' });
      const point = area?.geometry?.coordinates;
      if (Array.isArray(point) && point.length === 2) { around = { longitude: point[0], latitude: point[1] }; words = what; }
    }
    let features = await mapboxForward(words, around, env);
    if (!features.length && words !== query) features = await mapboxForward(query, null, env);

    const candidates = features.slice(0, CANDIDATES).flatMap(feature => {
      const p = feature?.properties || {}, name = clean(p.name, 120);
      if (!name) return [];
      const address = clean(p.full_address || p.place_formatted, 200), rating = Number(p.metadata?.rating);
      const [lng, lat] = Array.isArray(feature.geometry?.coordinates) ? feature.geometry.coordinates.map(Number) : [];
      const website = clean(p.metadata?.website, 300);
      return [{ name, address, rating: rating >= 0 && rating <= 5 ? rating : null, ratings: null, open: null, price: null, url: mapsLink(name, address),
        category: clean(Array.isArray(p.poi_category) ? p.poi_category[0] : '', 60) || null,
        area: [p.context?.place?.name, p.context?.region?.name].map(part => clean(part, 60)).filter(Boolean).join(', ') || null,
        ...(Number.isFinite(lat) && Number.isFinite(lng) && { lat: round(lat, 5), lng: round(lng, 5) }),
        website: /^https?:\/\//.test(website) ? website : null }];
    });
    await Promise.all(candidates.map(place => describe(place, env, self)));
    const found = candidates.map((place, i) => [place, i]).sort(([a, i], [b, j]) => Boolean(b.wiki) - Boolean(a.wiki) || i - j).slice(0, PLACES).map(([place]) => place);
    console.log(JSON.stringify({ event: 'places', provider: 'mapbox', results: found.length, near: Boolean(near), area: around !== near, ms: Date.now() - started }));
    return reply({ source: 'Mapbox', places: found }, 200, origin);
  } catch (error) {
    console.error(JSON.stringify({ event: 'places_failed', provider: 'mapbox', error: error.name, status: error.status, ms: Date.now() - started }));
    if (error.status === 429) return reply({ error: "Kani's places allowance is used up for now. Try again later." }, 429, origin);
    return reply({ error: error.name === 'TimeoutError' ? 'Places search timed out.' : 'Places search is unavailable right now.' }, 502, origin);
  }
}


function brief(text, limit = 260) {
  const whole = clean(text, 2000);
  return whole.length <= limit ? whole : whole.slice(0, limit).replace(/[\s,;:(]+\S*$/, '') + '…';
}

const round = (value, digits) => Math.round(value * 10 ** digits) / 10 ** digits;

async function mapboxForward(q, around, env, { types = 'poi', limit = String(CANDIDATES) } = {}) {
  const url = new URL(MAPBOX_UPSTREAM);
  url.search = new URLSearchParams({ q: q.slice(0, 256), access_token: env.MAPBOX_TOKEN, limit, types, language: 'en',
    ...(around && { proximity: `${around.longitude},${around.latitude}` }) }).toString();
  const upstream = await fetch(url, { signal: AbortSignal.timeout(15000) });
  if (!upstream.ok) {
    await upstream.body?.cancel();
    throw Object.assign(new Error('mapbox'), { name: 'UpstreamError', status: upstream.status });
  }
  const data = JSON.parse(await readLimited(upstream.body, MAX_UPSTREAM));
  return Array.isArray(data?.features) ? data.features : [];
}


const SMALL_WORDS = new Set(['the', 'of', 'and', 'at', 'in', 'a', 'an', 'de', 'la', 'le']);
const nameWords = text => clean(text, 200).toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '')
  .replace(/[^a-z0-9]+/g, ' ').split(' ').filter(word => word && !SMALL_WORDS.has(word));
function sameName(a, b) {
  const first = new Set(nameWords(a)), second = new Set(nameWords(b));
  if (!first.size || !second.size) return false;
  const shared = [...second].filter(word => first.has(word)).length;
  return shared / Math.max(first.size, second.size) >= 0.7;
}



async function describe(place, env, self) {
  if (place.lat === undefined) return;
  try {
    const url = new URL(WIKIPEDIA);
    url.search = new URLSearchParams({ action: 'query', generator: 'geosearch', ggscoord: `${place.lat}|${place.lng}`, ggsradius: '2000',
      ggslimit: '10', prop: 'pageimages|extracts|info', exintro: '1', explaintext: '1', exsentences: '1', piprop: 'thumbnail',
      pithumbsize: '480', inprop: 'url', format: 'json', formatversion: '2' }).toString();
    const response = await fetch(url, { headers: { 'User-Agent': WIKIPEDIA_AGENT }, signal: AbortSignal.timeout(4000) });
    if (response.ok) {
      const pages = JSON.parse(await readLimited(response.body, MAX_UPSTREAM))?.query?.pages;
      const page = (Array.isArray(pages) ? pages : []).find(candidate => sameName(place.name, candidate?.title));
      const wiki = typeof page?.fullurl === 'string' && page.fullurl.startsWith('https://en.wikipedia.org/') ? page.fullurl : null;
      if (wiki) {
        place.about = brief(page.extract) || null;
        place.wiki = wiki;
        const photo = page.thumbnail?.source;
        if (typeof photo === 'string' && /^https:\/\/(upload|thumb)\.wikimedia\.org\//.test(photo)) place.image = photo;
      }
    } else await response.body?.cancel();
  } catch {  }
  if (!place.image && self) place.image = await mapLink(self, place.lat, place.lng, env);
}

const hex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');
async function signature(at, env) {
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode('kani-map:' + env.MAPBOX_TOKEN), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return hex(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(at))).slice(0, 32);
}
async function mapLink(self, lat, lng, env) {
  const at = `${round(lat, 4)},${round(lng, 4)}`;
  return `${self}/map?at=${at}&sig=${await signature(at, env)}`;
}


async function staticMap(request, env) {
  const url = new URL(request.url), at = url.searchParams.get('at') || '', sig = url.searchParams.get('sig') || '';
  const match = at.match(/^(-?\d{1,2}(?:\.\d{1,4})?),(-?\d{1,3}(?:\.\d{1,4})?)$/);
  if (!env.MAPBOX_TOKEN || !match || Math.abs(match[1]) > 90 || Math.abs(match[2]) > 180 || sig !== await signature(at, env))
    return new Response('Not found.', { status: 404 });
  const cache = globalThis.caches?.default, key = new Request(`https://kani-map.cache/${at}`);
  const cached = await cache?.match(key);
  if (cached) return cached;
  const [lat, lng] = [match[1], match[2]];
  const upstream = await fetch(`${MAPBOX_STATIC}/pin-l+2f8f6a(${lng},${lat})/${lng},${lat},13,0/240x240@2x?access_token=${env.MAPBOX_TOKEN}`,
    { signal: AbortSignal.timeout(10000) });
  if (!upstream.ok || !(upstream.headers.get('Content-Type') || '').startsWith('image/')) {
    await upstream.body?.cancel();
    return new Response('Map unavailable.', { status: 502 });
  }
  const image = new Response(upstream.body, { headers: { 'Content-Type': upstream.headers.get('Content-Type'),
    'Cache-Control': 'public, max-age=86400', 'X-Content-Type-Options': 'nosniff', 'Cross-Origin-Resource-Policy': 'cross-origin' } });
  await cache?.put(key, image.clone());
  return image;
}

async function places(query, near, env, origin, extra = {}) {
  if (env.MAPBOX_TOKEN) return mapbox(query, near, env, origin, extra);
  if (!env.GOOGLE_MAPS_API_KEY) return reply({ error: 'Places search is not set up yet.' }, 503, origin);
  const started = Date.now();
  try {

    const body = { textQuery: query, pageSize: PLACES, languageCode: 'en', ...(near && { locationBias: { circle: { center: near, radius: 5000 } } }) };
    const upstream = await fetch(PLACES_UPSTREAM, {
      method: 'POST',
      headers: { 'X-Goog-Api-Key': env.GOOGLE_MAPS_API_KEY, 'X-Goog-FieldMask': PLACES_FIELDS, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(15000),
    });
    if (!upstream.ok) {
      await upstream.body?.cancel();
      console.error(JSON.stringify({ event: 'places_upstream_error', status: upstream.status, ms: Date.now() - started }));
      if (upstream.status === 429) return reply({ error: "Kani's places allowance is used up for now. Try again later." }, 429, origin);
      return reply({ error: 'Places search is unavailable right now.' }, 502, origin);
    }
    const data = JSON.parse(await readLimited(upstream.body, MAX_UPSTREAM));
    const found = (Array.isArray(data?.places) ? data.places : []).slice(0, PLACES).flatMap(place => {
      const url = typeof place?.googleMapsUri === 'string' && place.googleMapsUri.startsWith('https://') ? place.googleMapsUri : null;
      const name = clean(place?.displayName?.text, 120);
      if (!url || !name) return [];
      const rating = Number(place.rating), ratings = Number(place.userRatingCount), open = place.currentOpeningHours?.openNow;
      return [{ name, address: clean(place.formattedAddress, 200), rating: rating >= 0 && rating <= 5 ? rating : null,
        ratings: Number.isInteger(ratings) && ratings >= 0 ? ratings : null, open: typeof open === 'boolean' ? open : null, price: PRICES[place.priceLevel] || null, url }];
    });
    console.log(JSON.stringify({ event: 'places', results: found.length, near: Boolean(near), ms: Date.now() - started }));
    return reply({ source: 'Google Maps', places: found }, 200, origin);
  } catch (error) {
    console.error(JSON.stringify({ event: 'places_failed', error: error.name, ms: Date.now() - started }));
    return reply({ error: error.name === 'TimeoutError' ? 'Places search timed out.' : 'Places search is unavailable right now.' }, 502, origin);
  }
}


// ---------------------------------------------------------------- weather (OpenWeather, free 2.5 endpoints)
const OPENWEATHER = 'https://api.openweathermap.org';
const ICON = /^\d\d[dn]$/;
const round1 = x => Math.round(Number(x) * 10) / 10;

async function openWeather(path, params, env) {
  const url = new URL(path, OPENWEATHER);
  url.search = new URLSearchParams({ ...params, appid: env.OPENWEATHER_API_KEY }).toString();
  const upstream = await fetch(url, { signal: AbortSignal.timeout(10000) });
  if (!upstream.ok) {
    await upstream.body?.cancel();
    const error = new Error('upstream'); error.status = upstream.status; throw error;
  }
  return JSON.parse(await readLimited(upstream.body, MAX_UPSTREAM));
}

function condition(list) {
  const w = Array.isArray(list) ? list[0] : null;
  return { main: clean(w?.main, 40) || 'Clear', description: clean(w?.description, 80) || '', icon: ICON.test(w?.icon) ? w.icon : '01d', id: Number(w?.id) || 800 };
}

/** Current weather plus the next 24 hours and up to 5 days for a rounded point or a place name. Nothing is logged but timings. */
async function weather(body, env, origin) {
  const started = Date.now();
  try {
    let point = nearPoint(body.near), label = null;
    const where = clean(body.where, 100);
    if (!point) {
      if (!where) return reply({ error: 'Send {"near": {"lat": ..., "lng": ...}} or {"where": "city"}.' }, 400, origin);
      const found = await openWeather('/geo/1.0/direct', { q: where, limit: '1' }, env);
      const place = Array.isArray(found) ? found[0] : null;
      if (!place || !Number.isFinite(place.lat) || !Number.isFinite(place.lon)) return reply({ status: 'none', where }, 200, origin);
      point = { latitude: Math.round(place.lat * 100) / 100, longitude: Math.round(place.lon * 100) / 100 };
      label = { name: clean(place.name, 80), region: clean(place.state, 80) || null, country: clean(place.country, 8) || null };
    }
    const at = { lat: String(point.latitude), lon: String(point.longitude), units: 'metric' };
    const [now, forecast] = await Promise.all([openWeather('/data/2.5/weather', at, env), openWeather('/data/2.5/forecast', at, env)]);
    const offset = Number(now?.timezone) || Number(forecast?.city?.timezone) || 0;
    const list = Array.isArray(forecast?.list) ? forecast.list.slice(0, 40) : [];
    const hours = list.slice(0, 8).map(entry => ({ at: Number(entry.dt), temp: round1(entry.main?.temp), pop: Math.round((Number(entry.pop) || 0) * 100), ...condition(entry.weather) }));
    const days = new Map();
    const dayOf = seconds => new Date((seconds + offset) * 1000).toISOString().slice(0, 10);
    for (const entry of list) {
      const key = dayOf(Number(entry.dt)), hour = new Date((Number(entry.dt) + offset) * 1000).getUTCHours();
      const day = days.get(key) || { date: key, min: Infinity, max: -Infinity, pop: 0, pick: null, pickHour: 99 };
      day.min = Math.min(day.min, Number(entry.main?.temp_min ?? entry.main?.temp));
      day.max = Math.max(day.max, Number(entry.main?.temp_max ?? entry.main?.temp));
      day.pop = Math.max(day.pop, Math.round((Number(entry.pop) || 0) * 100));
      if (Math.abs(hour - 13) < Math.abs(day.pickHour - 13)) { day.pick = condition(entry.weather); day.pickHour = hour; }
      days.set(key, day);
    }
    const today = dayOf(Number(now?.dt) || Date.now() / 1000);
    const current = { at: Number(now?.dt) || 0, temp: round1(now?.main?.temp), feels: round1(now?.main?.feels_like), humidity: Math.round(Number(now?.main?.humidity) || 0),
      wind: round1(now?.wind?.speed), windDeg: Math.round(Number(now?.wind?.deg) || 0), clouds: Math.round(Number(now?.clouds?.all) || 0),
      visibility: Number.isFinite(now?.visibility) ? now.visibility : null, sunrise: Number(now?.sys?.sunrise) || null, sunset: Number(now?.sys?.sunset) || null, ...condition(now?.weather) };
    if (days.has(today)) { const d = days.get(today); d.min = Math.min(d.min, current.temp); d.max = Math.max(d.max, current.temp); }
    else days.set(today, { date: today, min: current.temp, max: current.temp, pop: 0, pick: condition(now?.weather) });
    const place = label || { name: clean(now?.name, 80) || clean(forecast?.city?.name, 80) || 'Your area', region: null, country: clean(now?.sys?.country, 8) || null };
    const result = { status: 'found', source: 'OpenWeather', place, offset, current, hours,
      days: [...days.values()].sort((a, b) => a.date.localeCompare(b.date)).slice(0, 6)
        .map(d => ({ date: d.date, min: round1(d.min), max: round1(d.max), pop: d.pop, ...(d.pick || condition(null)) })) };
    console.log(JSON.stringify({ event: 'weather', by: label ? 'name' : 'point', ms: Date.now() - started }));
    return reply(result, 200, origin, { 'Cache-Control': 'private, max-age=300' });
  } catch (error) {
    if (error instanceof RangeError) return reply({ error: 'Send a valid location.' }, 400, origin);
    console.error(JSON.stringify({ event: 'weather_failed', error: error.name, status: error.status || null, ms: Date.now() - started }));
    if (error.status === 401) return reply({ error: 'Weather is not set up correctly yet.' }, 503, origin);
    if (error.status === 429) return reply({ error: 'Too many weather lookups right now. Try again in a minute.' }, 429, origin);
    return reply({ error: error.name === 'TimeoutError' ? 'The weather service timed out.' : 'Weather is unavailable right now.' }, 502, origin);
  }
}

export default {
  fetch: (request, env, ctx) => handle(request, env, ctx),
};

async function handle(request, env, ctx) {
  {
    const requestOrigin = request.headers.get('Origin') || '';
    const origin = ALLOWED_ORIGINS.has(requestOrigin) || (env.DEV_ORIGIN && requestOrigin === env.DEV_ORIGIN) ? requestOrigin : null;
    const { pathname } = new URL(request.url);

    if (pathname === '/map' && request.method === 'GET') return staticMap(request, env);
    if (pathname !== '/search' && pathname !== '/places' && pathname !== '/weather') return reply({ error: 'Not found.' }, 404, origin);
    if (request.method === 'OPTIONS') {
      if (!origin) return new Response(null, { status: 403 });
      return new Response(null, { status: 204, headers: { 'Access-Control-Allow-Origin': origin, 'Access-Control-Allow-Methods': 'POST',
        'Access-Control-Allow-Headers': 'Content-Type, Authorization', 'Access-Control-Max-Age': '86400', Vary: 'Origin' } });
    }
    if (request.method !== 'POST') return reply({ error: 'Use POST.' }, 405, origin, { Allow: 'POST, OPTIONS' });

    if (!origin) return reply({ error: 'This search endpoint only serves the Kani website and app.' }, 403, null);



    if (!env.PER_VISITOR || !env.OVERALL) {
      console.warn(JSON.stringify({ event: 'rate_limits_missing' }));
    } else {
      const visitor = request.headers.get('CF-Connecting-IP') || 'unknown';
      const [perVisitor, overall] = await Promise.all([env.PER_VISITOR.limit({ key: visitor }), env.OVERALL.limit({ key: 'all' })]);
      if (!perVisitor.success || !overall.success) return reply({ error: 'Too many searches. Wait a minute and try again.' }, 429, origin, { 'Retry-After': '60' });
    }
    if (pathname === '/search' && !env.LANGSEARCH_API_KEY) return reply({ error: 'Web search is not set up yet.' }, 503, origin);
    if (pathname === '/weather' && !env.OPENWEATHER_API_KEY) return reply({ error: 'Weather is not set up yet.' }, 503, origin);

    const length = Number(request.headers.get('Content-Length'));
    if (!(length > 0 && length <= MAX_BODY)) return reply({ error: 'Send a small JSON body: {"query": "..."}.' }, 413, origin);
    let query, near, what, where, weatherBody;
    try {
      const body = JSON.parse(await readLimited(request.body, MAX_BODY));
      if (pathname === '/weather') weatherBody = body ?? {};
      query = body.query;
      near = pathname === '/places' ? nearPoint(body.near) : null;
      what = clean(body.what, MAX_QUERY);
      where = near ? '' : clean(body.where, 100);
    } catch {
      return reply({ error: 'Send JSON: {"query": "...", "near": {"lat": ..., "lng": ...}} (near is optional).' }, 400, origin);
    }
    query = typeof query === 'string' ? query.trim() : '';
    if (!weatherBody && (!query || query.length > MAX_QUERY)) return reply({ error: `Use a query of 1–${MAX_QUERY} characters.` }, 400, origin);
    // Each lookup costs money upstream: count it against the asker's daily allowance (lookups.js).
    const quota = await countLookup(request, env, ctx);
    if (quota && !quota.allowed) {
      return reply({ error: limitMessage(quota, env), code: 'daily_limit_reached', plan: quota.plan, limit: quota.limit, upgrade: UPGRADE }, 429, origin,
        { ...quotaHeaders(quota), 'Retry-After': String(Math.ceil((Date.parse(new Date().toISOString().slice(0, 10) + 'T00:00:00Z') + 86400000 - Date.now()) / 1000)) });
    }
    const counted = async answer => { const r = await answer; for (const [k, v] of Object.entries(quotaHeaders(quota))) r.headers.set(k, v); return r; };
    if (weatherBody) return counted(weather(weatherBody, env, origin));
    if (pathname === '/places') return counted(places(query, near, env, origin, { what, where, self: new URL(request.url).origin }));

    const started = Date.now();
    try {

      const upstream = await fetch(UPSTREAM, {
        method: 'POST',
        headers: { Authorization: `Bearer ${env.LANGSEARCH_API_KEY}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, count: RESULTS, contents: { text: true } }),
        signal: AbortSignal.timeout(15000),
      });
      if (!upstream.ok) {
        await upstream.body?.cancel();
        console.error(JSON.stringify({ event: 'upstream_error', status: upstream.status, ms: Date.now() - started }));
        if (upstream.status === 429) return reply({ error: "Kani's free search allowance is used up for today. It resets at 00:00 UTC." }, 429, origin);
        return reply({ error: 'Web search is unavailable right now.' }, 502, origin);
      }
      const data = JSON.parse(await readLimited(upstream.body, MAX_UPSTREAM));
      const pages = Array.isArray(data?.data?.webPages?.value) ? data.data.webPages.value : [];
      const results = pages.slice(0, RESULTS).flatMap(page => {
        const url = typeof page?.url === 'string' && (page.url.startsWith('https://') || page.url.startsWith('http://')) ? page.url : null;
        return url ? [{ title: clean(page.name, 200), url, text: clean(page.text ?? page.snippet, MAX_TEXT), date: clean(page.datePublished, 40) || null }] : [];
      });
      console.log(JSON.stringify({ event: 'search', results: results.length, ms: Date.now() - started }));
      return reply({ source: 'LangSearch', results }, 200, origin, quotaHeaders(quota));
    } catch (error) {
      console.error(JSON.stringify({ event: 'search_failed', error: error.name, ms: Date.now() - started }));
      return reply({ error: error.name === 'TimeoutError' ? 'Web search timed out.' : 'Web search is unavailable right now.' }, 502, origin);
    }
  }
}
