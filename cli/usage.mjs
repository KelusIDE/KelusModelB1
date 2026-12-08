// /usage: how many tokens Kani has written on this computer, over time, as a flowing area chart, with speed and price.
// Each reply appends one line of counts to a local file (never the messages): time, model, prompt tokens read, tokens written,
// milliseconds. Kani runs on this computer, so the price is $0; KANI_OUTPUT_PRICE (US dollars per million output tokens)
// shows what the same output would cost at a rate you choose. KANI_USAGE=off stops recording; KANI_USAGE_FILE moves the file.
import { appendFile, mkdir, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const HOUR = 3600e3, DAY = 24 * HOUR;
const BLOCKS = ' ▁▂▃▄▅▆▇█';
export const RANGES = ['24h', '7d', '30d', '90d', 'all'];

export function usageFile(env = process.env, platform = process.platform, home = os.homedir()) {
  if (env.KANI_USAGE_FILE) return path.resolve(env.KANI_USAGE_FILE);
  if (platform === 'win32') return path.join(env.LOCALAPPDATA || path.join(home, 'AppData', 'Local'), 'Kani', 'usage.jsonl');
  return path.join(env.XDG_STATE_HOME || path.join(home, '.local', 'state'), 'kani', 'usage.jsonl');
}

export const recording = (env = process.env) => !/^(?:off|0|false|no)$/i.test(env.KANI_USAGE || '');

/** Token totals of each loaded model right now; pass the result to spent() after the reply. */
export function snapshot(models) {
  return new Map([...new Set(models.filter(Boolean))].map(model => [model, { ...(model.usage || { input: 0, output: 0 }) }]));
}

/** One record per model that wrote tokens since the snapshot. */
export function spent(before, models, { started, now = Date.now(), source = 'model' } = {}) {
  const records = [];
  for (const model of new Set(models.filter(Boolean))) {
    const was = before.get(model) || { input: 0, output: 0 }, is = model.usage || { input: 0, output: 0 };
    const output = is.output - was.output, input = is.input - was.input;
    if (output > 0) records.push({ at: new Date(now).toISOString(), model: model.manifest?.name || 'Kani', source, input, output, ms: Math.max(0, now - started) });
  }
  return records;
}

export async function record(records, { file = usageFile(), env = process.env } = {}) {
  if (!records.length || !recording(env)) return;
  try {
    await mkdir(path.dirname(file), { recursive: true });
    await appendFile(file, records.map(r => JSON.stringify(r) + '\n').join(''), { mode: 0o600 });
  } catch { /* a full disk or read-only home must never break a chat */ }
}

export async function readUsage(file = usageFile()) {
  let text;
  try { text = await readFile(file, 'utf8'); } catch (error) { if (error.code === 'ENOENT') return []; throw error; }
  const records = [];
  for (const line of text.split('\n')) {
    try {
      const r = JSON.parse(line), at = Date.parse(r.at);
      if (Number.isFinite(at) && Number.isInteger(r.output) && r.output >= 0)
        records.push({ at, model: String(r.model || 'Kani'), input: Number.isInteger(r.input) ? r.input : 0, output: r.output, ms: Number(r.ms) > 0 ? Number(r.ms) : 0 });
    } catch { /* skip a torn or hand-edited line */ }
  }
  return records;
}

export async function clearUsage(file = usageFile()) { await rm(file, { force: true }); }

export function outputPrice(env = process.env) {
  const value = Number(env.KANI_OUTPUT_PRICE);
  return env.KANI_OUTPUT_PRICE && Number.isFinite(value) && value >= 0 ? value : 0;
}

const startOfDay = time => { const d = new Date(time); d.setHours(0, 0, 0, 0); return d.getTime(); };
const addDays = (time, days) => { const d = new Date(time); d.setDate(d.getDate() + days); return d.getTime(); };

/** Bucket starts (and the end) for a range, in local time: hours for 24h, 6-hour blocks for 7d, days otherwise. */
export function buckets(range, now, first = now) {
  if (range === '24h') {
    const top = new Date(now); top.setMinutes(0, 0, 0);
    return { unit: 'hour', starts: Array.from({ length: 24 }, (_, i) => top.getTime() - (23 - i) * HOUR), end: top.getTime() + HOUR };
  }
  if (range === '7d') {
    const top = new Date(now); top.setHours(Math.floor(top.getHours() / 6) * 6, 0, 0, 0);
    return { unit: '6 hours', starts: Array.from({ length: 28 }, (_, i) => top.getTime() - (27 - i) * 6 * HOUR), end: top.getTime() + 6 * HOUR };
  }
  const today = startOfDay(now);
  const days = range === '90d' ? 90 : range === 'all' ? Math.max(2, Math.round((today - startOfDay(first)) / DAY) + 1) : 30;
  return { unit: 'day', starts: Array.from({ length: days }, (_, i) => addDays(today, i - days + 1)), end: addDays(today, 1) };
}

export function compact(n) {
  if (n < 1000) return String(Math.round(n));
  if (n < 1e6) return (n / 1e3).toFixed(n < 1e4 ? 1 : 0).replace(/\.0$/, '') + 'k';
  return (n / 1e6).toFixed(n < 1e7 ? 1 : 0).replace(/\.0$/, '') + 'M';
}
const money = dollars => '$' + (dollars > 0 && dollars < 1 ? dollars.toFixed(4) : dollars.toFixed(2));
const plain = t => ({ color: (_, text) => text, bold: text => text, gradient: text => text });

/** The flowing area chart: values at bucket centres, joined smoothly across the columns, drawn in eighth blocks. */
export function flowChart(values, { columns, rows = 8, t = plain() }) {
  const max = Math.max(...values);
  const at = x => {
    if (values.length === 1) return values[0];
    if (values.length > columns) {  // more buckets than columns: each column is the mean of the buckets it covers
      const from = Math.floor(x * values.length / columns), to = Math.max(from + 1, Math.floor((x + 1) * values.length / columns));
      return values.slice(from, to).reduce((a, b) => a + b, 0) / (to - from);
    }
    // Each bucket sits on its own column (so no peak is lost between columns); the columns between are joined in a line.
    const column = i => Math.round(i * (columns - 1) / (values.length - 1));
    let i = 0;
    while (i < values.length - 2 && column(i + 1) <= x) i++;
    const f = Math.min(1, (x - column(i)) / Math.max(1, column(i + 1) - column(i)));
    return values[i] + (values[i + 1] - values[i]) * f;
  };
  const heights = Array.from({ length: columns }, (_, x) => (max ? at(x) / max : 0) * rows * 8);
  const lines = [];
  for (let row = rows - 1; row >= 0; row--) {
    const text = heights.map(h => BLOCKS[Math.max(0, Math.min(8, Math.round(h - row * 8)))]).join('');
    lines.push(t.gradient(text, ['mint', 'teal', 'coral'], columns));
  }
  return lines;
}

function label(time, unit) {
  const d = new Date(time);
  if (unit === 'hour') return d.toLocaleTimeString('en-US', { hour: 'numeric' }).replace(' ', '').toLowerCase();
  if (unit === '6 hours') return d.toLocaleDateString('en-US', { weekday: 'short' });
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

/** The whole /usage screen. records from readUsage(); columns = terminal width; t = ui.mjs theme (plain when omitted). */
export function usageReport(records, { range = '30d', now = Date.now(), columns = 80, t = plain(), price = 0, file = '' } = {}) {
  const inner = Math.max(30, Math.min(columns, 100) - 4);
  const first = records.reduce((a, r) => Math.min(a, r.at), now);
  const { unit, starts, end } = buckets(range, now, first);
  const inRange = records.filter(r => r.at >= starts[0] && r.at < end);
  const values = starts.map((start, i) => inRange.filter(r => r.at >= start && r.at < (starts[i + 1] ?? end)).reduce((a, r) => a + r.output, 0));
  const sum = (list, key) => list.reduce((a, r) => a + r[key], 0);
  const since = time => records.filter(r => r.at >= time && r.at < now + DAY);
  const lines = ['  ' + t.bold('Usage') + t.color('muted', ` · output tokens per ${unit} · ${range === 'all' ? 'all time' : 'last ' + range.replace('h', ' hours').replace('d', ' days')}`), ''];
  if (!sum(inRange, 'output')) {
    lines.push('  ' + t.color('muted', records.length ? 'Nothing written in this range. Try /usage all.' : 'No replies recorded yet. Ask Kani something, then run /usage again.'));
  } else {
    const gutter = 7, chart = flowChart(values, { columns: inner - gutter, t }), max = Math.max(...values);
    chart.forEach((row, i) => {
      const tick = i === 0 ? compact(max) : i === Math.floor(chart.length / 2) ? compact(max / 2) : '';
      lines.push('  ' + t.color('muted', tick.padStart(gutter - 2) + ' ┤') + row);
    });
    const width = inner - gutter, left = label(starts[0], unit), middle = label(starts[Math.floor(starts.length / 2)], unit), right = unit === 'day' ? 'today' : 'now';
    const axis = Array(width).fill(' ');
    const put = (text, at) => [...text].forEach((c, i) => { if (at + i >= 0 && at + i < width) axis[at + i] = c; });
    put(left, 0); put(middle, Math.floor(width / 2 - middle.length / 2)); put(right, width - right.length);
    lines.push('  ' + t.color('muted', '0'.padStart(gutter - 2) + ' └' + '─'.repeat(width - 1)));
    lines.push('  ' + ' '.repeat(gutter) + t.color('muted', axis.join('')));
  }
  const today = since(startOfDay(now)), week = since(now - 7 * DAY), month = since(now - 30 * DAY);
  const row = (name, value) => '  ' + t.color('muted', name.padEnd(15)) + value;
  const totals = [['today', today], ['7 days', week], ['30 days', month], ['all', records]];
  lines.push('', row('Output tokens', totals.map(([name, list]) => `${name} ${t.bold(sum(list, 'output').toLocaleString('en-US'))}`).join(t.color('muted', ' · '))));
  const replies = list => new Set(list.map(r => r.at)).size;  // a reply handed to Cide has one record per model, same time
  lines.push(row('Replies', totals.map(([name, list]) => `${name} ${replies(list).toLocaleString('en-US')}`).join(t.color('muted', ' · '))));
  const timed = inRange.filter(r => r.ms > 0);
  if (timed.length) lines.push(row('Speed', `${(sum(timed, 'output') / (sum(timed, 'ms') / 1000)).toFixed(1)} tokens/s in this range` + t.color('muted', ` · prompts read ${sum(inRange, 'input').toLocaleString('en-US')} tokens`)));
  if (price > 0) {
    lines.push(row('Price', `$${price < 0.01 ? price.toPrecision(2) : price.toFixed(2)} per 1M output tokens ` + t.color('muted', '(your KANI_OUTPUT_PRICE estimate)')));
    lines.push(row('', `this range ${t.bold(money(sum(inRange, 'output') / 1e6 * price))}` + t.color('muted', ' · ') + `all time ${money(sum(records, 'output') / 1e6 * price)}` + t.color('muted', ' · Kani itself is free')));
  } else {
    lines.push(row('Price', `${t.bold('$0.00')} per 1M output tokens ` + t.color('muted', '· free, it runs on this computer')));
  }
  const byModel = [...inRange.reduce((map, r) => map.set(r.model, (map.get(r.model) || 0) + r.output), new Map())].sort((a, b) => b[1] - a[1]).slice(0, 4);
  const total = sum(inRange, 'output');
  byModel.forEach(([name, output], i) => {
    const bar = '█'.repeat(Math.max(1, Math.round(output / total * 12)));
    lines.push(row(i ? '' : 'By model', t.color(['teal', 'coral', 'gold', 'blue'][i], bar) + ' ' + name + t.color('muted', ` ${output.toLocaleString('en-US')} (${Math.round(output / total * 100)}%)`)));
  });
  if (file) lines.push('', '  ' + t.color('muted', `Counts only, no messages: ${file}`), '  ' + t.color('muted', '/usage 24h|7d|30d|90d|all · /usage clear deletes it · KANI_USAGE=off stops it'));
  return lines.join('\n') + '\n';
}
