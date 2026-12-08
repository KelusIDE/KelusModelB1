import test from 'node:test';
import assert from 'node:assert/strict';
import { weatherRequest, weatherText, findWeather, defaultUnit } from '../../site/weather.js';
import { weatherArt, picture } from '../weather-art.mjs';

const ANSI = /\x1b\[[0-9;]*m/g;
const now = 1795063718, offset = 32400;
const result = { status: 'found', source: 'OpenWeather', offset, request: { where: 'Seoul', when: 'tomorrow' }, place: { name: 'Seoul', region: null, country: 'KR' },
  current: { at: now, temp: 4.8, feels: -0.4, humidity: 38, wind: 8.8, windDeg: 310, clouds: 0, visibility: 10000, sunrise: now - 20000, sunset: now + 10000, main: 'Clear', description: 'clear sky', icon: '01d', id: 800 },
  hours: Array.from({ length: 8 }, (_, i) => ({ at: now + i * 10800, temp: 5 - i, pop: i === 1 ? 40 : 0, main: 'Rain', description: 'light rain', icon: i === 1 ? '10n' : '01n', id: 500 })),
  days: ['2026-11-19', '2026-11-20', '2026-11-21'].map((date, i) => ({ date, min: -2 + i, max: 6 + i, pop: i === 1 ? 60 : 0, main: 'Clear', description: 'clear sky', icon: i === 1 ? '13d' : '01d', id: 800 })) };

test('weather questions are told apart from questions about weather', () => {
  assert.deepEqual(weatherRequest('weather in Tokyo tomorrow'), { where: 'Tokyo', when: 'tomorrow' });
  assert.deepEqual(weatherRequest('will it rain today?'), { where: null, when: 'today' });
  assert.deepEqual(weatherRequest('Paris weather'), { where: 'Paris', when: 'now' });
  for (const text of ['why does it rain', 'write a poem about the weather', 'make a weather app in python', 'what is the temperature of the sun', 'I love rainy days'])
    assert.equal(weatherRequest(text), null, text);
});

test('the reply text names the place, the temperature and tomorrow when asked', () => {
  const text = weatherText(result, 'C');
  assert.match(text, /^Now in Seoul, KR: 5°C, clear sky \(feels like 0°C\)\./);
  assert.match(text, /Tomorrow: -1°C to 7°C, clear sky, 60% chance of rain\./);
  assert.match(weatherText({ status: 'location', request: { where: null } }), /location/);
  assert.equal(defaultUnit('en-US'), 'F');
  assert.equal(defaultUnit('ko-KR'), 'C');
});

test('the ASCII block draws the sky, the hours and the days, and has no colour codes when piped', () => {
  const plain = weatherArt(result, { unit: 'C', columns: 80, mode: 0 });
  assert.equal(ANSI.test(plain), false);
  assert.match(plain, /Seoul, KR/);
  assert.match(plain, /--\(     \)--/, 'the sun');
  assert.match(plain, /5°C  Clear sky/);
  assert.match(plain, /tomorrow -1° to 7°/);
  assert.match(plain, /Soon/);
  assert.match(plain, /Tomorrow/);
  assert.match(plain, /Weather data: OpenWeather/);
  assert.ok(plain.split('\n').every(line => [...line].length <= 80), 'fits 80 columns');
  const coloured = weatherArt(result, { unit: 'F', columns: 80, mode: 3 });
  assert.match(coloured, /\x1b\[38;2;255;205;80m/);
  assert.equal(coloured.replace(ANSI, '').includes('41°F'), true);
  assert.equal(picture('13n'), 'snow');
  assert.equal(picture('02n'), 'partlyNight');
});

test('the CLI asks the Worker with an allowed origin and no location', async () => {
  let sent;
  const fetcher = async (url, options) => { sent = { url, options }; return new Response(JSON.stringify({ status: 'none', where: 'Atlantis' })); };
  const found = await findWeather({ where: 'Atlantis', when: 'now' }, { fetcher });
  assert.equal(found.status, 'none');
  assert.match(sent.url, /\/weather$/);
  assert.equal(sent.options.headers.Origin, 'https://kelus-b1.web.app');
  assert.deepEqual(JSON.parse(sent.options.body), { where: 'Atlantis' });
});
