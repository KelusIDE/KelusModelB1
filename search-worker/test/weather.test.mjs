import test from 'node:test';
import assert from 'node:assert/strict';
import worker from '../src/index.js';

const ENV = { OPENWEATHER_API_KEY: 'test-key' };
const ask = (body, { origin = 'https://kani.kelus.org', env = ENV } = {}) => {
  const text = JSON.stringify(body);
  return worker.fetch(new Request('https://kani-search.test/weather', { method: 'POST', body: text,
    headers: { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': String(new TextEncoder().encode(text).length) } }), env);
};

// a midday reading; Seoul is UTC+9
const NOW = { dt: 1779105600, timezone: 32400, name: 'Jongno', sys: { country: 'KR', sunrise: 1779055200, sunset: 1779091800 },
  main: { temp: 11.46, feels_like: 9.8, humidity: 61 }, wind: { speed: 3.1, deg: 300 }, clouds: { all: 20 }, visibility: 10000,
  weather: [{ id: 801, main: 'Clouds', description: 'few clouds', icon: '02n' }] };
const FORECAST = { city: { name: 'Seoul', timezone: 32400 }, list: Array.from({ length: 40 }, (_, i) => ({
  dt: 1779105600 + i * 10800, pop: i === 3 ? 0.62 : 0.1,
  main: { temp: 8 + (i % 8), temp_min: 7 + (i % 8), temp_max: 9 + (i % 8) },
  weather: [i === 3 ? { id: 500, main: 'Rain', description: 'light rain', icon: '10d' } : { id: 800, main: 'Clear', description: 'clear sky', icon: 'javascript:1' }] })) };

function upstream(t, sent) {
  t.mock.method(globalThis, 'fetch', async url => {
    const u = new URL(url);
    sent.push(u);
    if (u.pathname === '/geo/1.0/direct') return new Response(JSON.stringify(u.searchParams.get('q') === 'Nowhereville' ? [] : [{ name: 'Seoul', state: null, country: 'KR', lat: 37.5666791, lon: 126.9782914 }]));
    if (u.pathname === '/data/2.5/weather') return new Response(JSON.stringify(NOW));
    if (u.pathname === '/data/2.5/forecast') return new Response(JSON.stringify(FORECAST));
    return new Response('{}', { status: 404 });
  });
}

test('weather near you sends only a rounded point and the key, and returns current, hours and days', async t => {
  const sent = [];
  upstream(t, sent);
  const response = await ask({ near: { lat: 37.571234, lng: 126.976543 } });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('Access-Control-Allow-Origin'), 'https://kani.kelus.org');
  const result = await response.json();
  assert.deepEqual(sent.map(u => u.pathname).sort(), ['/data/2.5/forecast', '/data/2.5/weather']);
  for (const u of sent) {
    assert.equal(u.origin, 'https://api.openweathermap.org');
    assert.equal(u.searchParams.get('lat'), '37.57');
    assert.equal(u.searchParams.get('lon'), '126.98');
    assert.equal(u.searchParams.get('units'), 'metric');
    assert.equal(u.searchParams.get('appid'), 'test-key');
  }
  assert.equal(result.status, 'found');
  assert.deepEqual(result.place, { name: 'Jongno', region: null, country: 'KR' });
  assert.equal(result.offset, 32400);
  assert.equal(result.current.temp, 11.5);
  assert.equal(result.current.icon, '02n');
  assert.equal(result.current.description, 'few clouds');
  assert.equal(result.hours.length, 8);
  assert.equal(result.hours[3].pop, 62);
  assert.equal(result.hours[3].icon, '10d');
  assert.equal(result.hours[0].icon, '01d', 'an unexpected icon code is replaced, never passed through');
  assert.ok(result.days.length >= 5 && result.days.length <= 6);
  assert.equal(result.days[0].date, new Date((NOW.dt + 32400) * 1000).toISOString().slice(0, 10));
  assert.ok(result.days.every(d => d.min <= d.max));
  assert.equal(JSON.stringify(result).includes('test-key'), false);
});

test('weather for a named city looks the city up first', async t => {
  const sent = [];
  upstream(t, sent);
  const result = await (await ask({ where: 'Seoul' })).json();
  assert.equal(sent[0].pathname, '/geo/1.0/direct');
  assert.equal(sent[0].searchParams.get('q'), 'Seoul');
  assert.equal(sent[1].searchParams.get('lat'), '37.57');
  assert.deepEqual(result.place, { name: 'Seoul', region: null, country: 'KR' });
});

test('an unknown city says so', async t => {
  upstream(t, []);
  assert.deepEqual(await (await ask({ where: 'Nowhereville' })).json(), { status: 'none', where: 'Nowhereville' });
});

test('weather needs the key, an allowed origin and a valid place', async t => {
  upstream(t, []);
  assert.equal((await ask({ where: 'Seoul' }, { env: {} })).status, 503);
  assert.equal((await ask({ where: 'Seoul' }, { origin: 'https://evil.example' })).status, 403);
  assert.equal((await ask({ near: { lat: 200, lng: 0 } })).status, 400);
  assert.equal((await ask({})).status, 400);
});

test('a rejected key is reported as not set up, not passed through', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response('{"cod":401}', { status: 401 }));
  const response = await ask({ where: 'Seoul' });
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), { error: 'Weather is not set up correctly yet.' });
});
