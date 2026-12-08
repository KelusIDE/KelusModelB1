// ASCII weather for the terminal: a picture of the sky (drawn here), the numbers beside it, the next 24 hours and the next days.
// Data comes from site/weather.js (OpenWeather through Kani's search Worker). Colours follow ui.mjs colorMode(); none when piped.
import { colorMode } from './ui.mjs';
import { dayName, localDate, placeName, toUnit } from '../site/weather.js';

const ESC = '\x1b[';
const RGB = { y: [255, 205, 80], w: [236, 240, 246], g: [150, 158, 170], b: [110, 176, 255], c: [170, 225, 255], v: [255, 222, 90], m: [246, 236, 196] };

// Each picture: 5 rows of 14 columns, and a mask of the same shape naming each character's colour (space = default).
const ART = {
  clear: [
    ['    \\  |  /   ', '    y  y  y   '],
    ['     .---.    ', '     yyyyy    '],
    ['  --(     )-- ', '  yyy     yyy '],
    ["     '---'    ", '     yyyyy    '],
    ['    /  |  \\   ', '    y  y  y   ']],
  night: [
    ['      .--.    ', '      mmmm    '],
    ["    .'  .'  * ", '    mm  mm  w '],
    ['    |  (      ', '    m  m      '],
    ["    '.  '._ * ", '    mm  mmm w '],
    ["      '--'    ", '      mmmm    ']],
  partly: [
    ['   \\  |  /    ', '   y  y  y    '],
    ['    .-. .--.  ', '    yyy wwww  '],
    [' --(  .(    ).', ' yyy  ww    ww'],
    ['    (___.____)', '    wwwwwwwwww'],
    ['              ', '              ']],
  partlyNight: [
    ['     .-.      ', '     mmm      '],
    ["    (  ( .--. ", '    m  m wwww '],
    ["     '-.(    ).", '     mmww    ww'],
    ['     (___.____)', '     wwwwwwwwww'],
    ['              ', '              ']],
  clouds: [
    ['              ', '              '],
    ['      .--.    ', '      wwww    '],
    ['   .-(    )-. ', '   www    www '],
    ['  (___.__.___)', '  wwwwwwwwwwww'],
    ['              ', '              ']],
  rain: [
    ['      .--.    ', '      gggg    '],
    ['   .-(    )-. ', '   ggg    ggg '],
    ['  (___.__.___)', '  gggggggggggg'],
    ['    / / / / / ', '    b b b b b '],
    ['   / / / / /  ', '   b b b b b  ']],
  storm: [
    ['      .--.    ', '      gggg    '],
    ['   .-(    )-. ', '   ggg    ggg '],
    ['  (___.__.___)', '  gggggggggggg'],
    ['    / _/ / /  ', '    b vv b b  '],
    ['   / /  / /   ', '   b v  b b   ']],
  snow: [
    ['      .--.    ', '      wwww    '],
    ['   .-(    )-. ', '   www    www '],
    ['  (___.__.___)', '  wwwwwwwwwwww'],
    ['    *  *  *   ', '    c  c  c   '],
    ['      *  *  * ', '      c  c  c ']],
  mist: [
    ['              ', '              '],
    ['  _ - _ - _ - ', '  g g g g g g '],
    ['   - _ - _ - _', '   g g g g g g'],
    ['  _ - _ - _ - ', '  g g g g g g '],
    ['              ', '              ']],
};
// Three-character pictures for the hour and day rows.
const MINI = { clear: ['(o)', 'yyy'], night: [' ) ', ' m '], partly: ['o()', 'yww'], partlyNight: [')()', 'mww'], clouds: ['(_)', 'www'],
  rain: ['///', 'bbb'], storm: ['/_/', 'vbv'], snow: ['* *', 'c c'], mist: ['~~~', 'ggg'] };

export function picture(icon = '01d') {
  const kind = icon.slice(0, 2), night = icon.endsWith('n');
  if (kind === '01') return night ? 'night' : 'clear';
  if (kind === '02') return night ? 'partlyNight' : 'partly';
  if (kind === '09' || kind === '10') return 'rain';
  if (kind === '11') return 'storm';
  if (kind === '13') return 'snow';
  if (kind === '50') return 'mist';
  return 'clouds';
}

function painter(mode) {
  const to256 = ([r, g, b]) => 16 + 36 * Math.round(r / 51) + 6 * Math.round(g / 51) + Math.round(b / 51);
  const fg = rgb => (mode === 3 ? `${ESC}38;2;${rgb.join(';')}m` : `${ESC}38;5;${to256(rgb)}m`);
  const paint = (text, mask) => {
    if (!mode) return text;
    let out = '', current = ' ';
    [...text].forEach((char, i) => {
      const want = mask?.[i] && mask[i] !== ' ' && char !== ' ' ? mask[i] : ' ';
      if (want !== current) { out += want === ' ' ? `${ESC}39m` : fg(RGB[want]); current = want; }
      out += char;
    });
    return out + (current === ' ' ? '' : `${ESC}39m`);
  };
  return { paint, dim: text => (mode ? `${ESC}2m${text}${ESC}22m` : text), bold: text => (mode ? `${ESC}1m${text}${ESC}22m` : text),
    color: (code, text) => (mode ? fg(RGB[code]) + text + `${ESC}39m` : text) };
}

const COMPASS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
const ARROWS = ['↓', '↙', '←', '↖', '↑', '↗', '→', '↘']; // where the wind blows to, from each compass point
const clock = (seconds, offset, minutes = false) =>
  localDate(seconds, offset).toLocaleTimeString('en-US', { hour: 'numeric', ...(minutes && { minute: '2-digit' }), timeZone: 'UTC' });
const pad = (text, size) => text + ' '.repeat(Math.max(0, size - [...text].length));
const left = (text, size) => ' '.repeat(Math.max(0, size - [...text].length)) + text;

/** The whole weather block, ready to print. columns: terminal width; mode: 0 (plain) to 3 (true colour). */
export function weatherArt(result, { unit = 'C', columns = 80, mode = colorMode() } = {}) {
  const p = painter(mode);
  const { current, hours, place, offset } = result;
  const today = localDate(current.at, offset).toISOString().slice(0, 10);
  const days = result.days.filter(d => !(d.date === today && d.min === d.max));
  const t = c => `${toUnit(c, unit)}°`;
  const todayRow = days.find(d => d.date === today);
  const wind = unit === 'F' ? `${Math.round(current.wind * 2.237)} mph` : `${Math.round(current.wind * 3.6)} km/h`;
  const point = Math.round(current.windDeg / 45) % 8;
  const daytime = current.sunrise && current.sunset && current.at > current.sunrise && current.at < current.sunset;
  const description = (current.description || current.main).replace(/^./, c => c.toUpperCase());
  const facts = [
    p.bold(`${t(current.temp)}${unit}`) + '  ' + description,
    p.dim(`feels ${t(current.feels)} · humidity ${current.humidity}%`),
    p.dim(`wind ${wind} ${COMPASS[point]} ${ARROWS[point]}`) + (current.sunrise && current.sunset ? p.dim(` · ${daytime ? 'sunset' : 'sunrise'} ${clock(daytime ? current.sunset : current.sunrise, offset, true)}`) : ''),
    todayRow ? p.dim(`today ${t(todayRow.min)} to ${t(todayRow.max)}${todayRow.pop >= 20 ? ` · ${todayRow.pop}% rain` : ''}`) : '',
    '',
  ];
  // Asked about tomorrow: say it beside the picture, not only in the day list.
  const next = result.request?.when === 'tomorrow' ? days.find(d => d.date > today) : null;
  if (next) facts[4] = p.bold(`tomorrow ${t(next.min)} to ${t(next.max)}`) + p.dim(`, ${next.description || next.main.toLowerCase()}${next.pop >= 20 ? `, ${next.pop}% rain` : ''}`);
  const art = ART[picture(current.icon)];
  const lines = [
    '  ' + p.bold(placeName(place)) + p.dim(` · ${localDate(current.at, offset).toLocaleDateString('en-US', { weekday: 'long', timeZone: 'UTC' })} ${clock(current.at, offset, true)} local`),
    '',
    ...art.map(([text, mask], i) => '  ' + p.paint(pad(text, 15), mask) + '  ' + facts[i]),
  ];
  const cell = 7, fitHours = Math.max(3, Math.min(hours.length, Math.floor((columns - 4) / cell)));
  const shown = hours.slice(0, fitHours);
  lines.push('', '  ' + shown.map((h, i) => p.dim(pad(i === 0 ? 'Soon' : clock(h.at, offset), cell))).join(''),
    '  ' + shown.map(h => { const [text, mask] = MINI[picture(h.icon)]; return p.paint(pad(text, cell), mask); }).join(''),
    '  ' + shown.map(h => pad(t(h.temp), cell)).join(''),
    '  ' + shown.map(h => p.color('b', pad(h.pop >= 20 ? `${h.pop}%` : '', cell))).join(''));
  const lows = Math.min(...days.map(d => d.min)), highs = Math.max(...days.map(d => d.max)), span = Math.max(1, highs - lows);
  const barSize = Math.max(8, Math.min(24, columns - 44));
  lines.push('');
  for (const day of days) {
    const from = Math.round(((day.min - lows) / span) * barSize), to = Math.max(from + 1, Math.round(((day.max - lows) / span) * barSize));
    const bar = p.dim('─'.repeat(from)) + p.color('y', '━'.repeat(to - from)) + p.dim('─'.repeat(barSize - to));
    const [text, mask] = MINI[picture(day.icon)];
    lines.push('  ' + pad(dayName(day.date, today), 11) + p.paint(text, mask) + '  ' + left(t(day.min), 5) + ' ' + bar + ' ' + pad(t(day.max), 5)
      + (day.pop >= 20 ? p.color('b', `${day.pop}%`) : ''));
  }
  lines.push('', '  ' + p.dim('Weather data: OpenWeather (openweathermap.org)'));
  return lines.join('\n') + '\n';
}
