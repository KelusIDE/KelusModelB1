import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { execFile } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { Model } from '../../site/b1.js';
import { buckets, clearUsage, compact, flowChart, outputPrice, readUsage, record, recording, snapshot, spent, usageFile, usageReport } from '../usage.mjs';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const run = promisify(execFile);

test('the usage file lives in the per-user state folder, or where KANI_USAGE_FILE says', () => {
  assert.equal(usageFile({}, 'darwin', '/Users/a'), '/Users/a/.local/state/kani/usage.jsonl');
  assert.equal(usageFile({ XDG_STATE_HOME: '/s' }, 'linux', '/home/a'), '/s/kani/usage.jsonl');
  assert.equal(usageFile({ LOCALAPPDATA: 'C:\\Users\\a\\AppData\\Local' }, 'win32', 'C:\\Users\\a'), path.join('C:\\Users\\a\\AppData\\Local', 'Kani', 'usage.jsonl'));
  assert.equal(usageFile({ KANI_USAGE_FILE: '/tmp/u.jsonl' }, 'linux', '/home/a'), '/tmp/u.jsonl');
  assert.equal(recording({}), true);
  assert.equal(recording({ KANI_USAGE: 'off' }), false);
});

test('the engine counts prompt tokens read and tokens written, per model', async () => {
  const manifest = JSON.parse(await readFile(path.join(ROOT, 'site/model/b1.json'), 'utf8'));
  const bytes = await readFile(path.join(ROOT, 'site/model/b1.bin'));
  const model = new Model(manifest, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  const before = snapshot([model, null, model]);
  let text = '';
  for (const piece of model.generate([{ role: 'user', content: 'Say hello.' }], { maxTokens: 6 })) text += piece;
  assert.ok(model.usage.output >= 1 && model.usage.output <= 6, String(model.usage.output));
  assert.ok(model.usage.input > 3);
  const [entry, ...rest] = spent(before, [model], { started: 1000, now: 1500, source: 'model' });
  assert.equal(rest.length, 0);
  assert.deepEqual({ ...entry, at: undefined }, { at: undefined, model: manifest.name, source: 'model', input: model.usage.input, output: model.usage.output, ms: 500 });
  assert.deepEqual(spent(snapshot([model]), [model], { started: 0 }), [], 'nothing written, nothing recorded');
});

test('records are counts only, appended, read back, and cleared', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'kani-usage-'));
  const file = path.join(directory, 'nested', 'usage.jsonl');
  try {
    await record([{ at: '2026-11-19T10:00:00.000Z', model: 'Kani Otter 4.13', source: 'model', input: 20, output: 40, ms: 1000 }], { file, env: {} });
    await record([{ at: '2026-11-19T11:00:00.000Z', model: 'Cide 5.1', source: 'cide', input: 30, output: 60, ms: 2000 }], { file, env: {} });
    await record([{ at: '2026-11-19T12:00:00.000Z', model: 'x', input: 1, output: 1, ms: 1 }], { file, env: { KANI_USAGE: 'off' } });
    await writeFile(file, (await readFile(file, 'utf8')) + '{"torn\n', 'utf8');
    const records = await readUsage(file);
    assert.deepEqual(records.map(r => [r.model, r.output]), [['Kani Otter 4.13', 40], ['Cide 5.1', 60]]);
    assert.ok(!(await readFile(file, 'utf8')).includes('content'));
    await clearUsage(file);
    assert.deepEqual(await readUsage(file), []);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('ranges bucket in local time and the chart keeps every peak', () => {
  const now = new Date(2026, 10, 19, 15, 30).getTime();
  const day = buckets('30d', now);
  assert.equal(day.starts.length, 30);
  assert.equal(new Date(day.starts.at(-1)).getHours(), 0);
  assert.equal(new Date(day.end).getDate(), 20);
  assert.equal(buckets('24h', now).starts.length, 24);
  assert.equal(buckets('7d', now).starts.length, 28);
  assert.equal(buckets('all', now, now - 3 * 86400e3).starts.length, 4);
  const lines = flowChart([0, 10, 0, 4, 2], { columns: 23, rows: 4 });
  assert.equal(lines.length, 4);
  assert.ok(lines.every(line => [...line].length === 23));
  assert.ok(lines[0].includes('█'), 'the largest bucket reaches the top row');
  assert.equal(flowChart(Array.from({ length: 200 }, (_, i) => i), { columns: 40 })[0].length, 40, 'more buckets than columns are averaged');
  assert.deepEqual([compact(999), compact(1500), compact(12345), compact(2_500_000)], ['999', '1.5k', '12k', '2.5M']);
});

test('the report shows totals, speed, price and models, and fits the terminal', () => {
  const now = new Date(2026, 10, 19, 15, 30).getTime();
  const at = hoursAgo => now - hoursAgo * 3600e3;
  const records = [
    { at: at(1), model: 'Kani Otter 4.13', input: 10, output: 300, ms: 10000 },
    { at: at(1), model: 'Cide 5.1', input: 10, output: 100, ms: 10000 },
    { at: at(50), model: 'Kani Otter 4.13', input: 10, output: 600, ms: 20000 },
    { at: at(24 * 40), model: 'Kani Otter 4.13', input: 10, output: 5000, ms: 1000 },
  ];
  const free = usageReport(records, { now, columns: 80, file: '~/.local/state/kani/usage.jsonl' });
  assert.match(free, /Output tokens  today 400 · 7 days 1,000 · 30 days 1,000 · all 6,000/);
  assert.match(free, /Replies        today 1 · 7 days 2 · 30 days 2 · all 3/);
  assert.match(free, /Speed          25\.0 tokens\/s/);
  assert.match(free, /\$0\.00 per 1M output tokens · free, it runs on this computer/);
  assert.match(free, /Kani Otter 4\.13 900 \(90%\)/);
  assert.ok(free.split('\n').every(line => [...line].length <= 80), 'no line is wider than the terminal');
  assert.ok(!/\x1b\[/.test(free), 'no colour without a theme');
  const priced = usageReport(records, { now, price: 0.6, range: 'all', columns: 80 });
  assert.ok(priced.split('\n').every(line => [...line].length <= 80));
  assert.match(priced, /\$0\.60 per 1M output tokens/);
  assert.match(priced, /this range \$0\.0036/);
  assert.match(usageReport([], { now }), /No replies recorded yet/);
  assert.match(usageReport(records, { now, range: '24h' }), /per hour · last 24 hours/);
  assert.equal(outputPrice({ KANI_OUTPUT_PRICE: '1.25' }), 1.25);
  assert.equal(outputPrice({ KANI_OUTPUT_PRICE: '-1' }), 0);
});

test('kani /usage prints the report without loading a model', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'kani-usage-cli-'));
  const file = path.join(directory, 'usage.jsonl');
  try {
    await writeFile(file, JSON.stringify({ at: new Date().toISOString(), model: 'Kani Otter 4.13', input: 5, output: 42, ms: 1000 }) + '\n');
    const env = { ...process.env, KANI_USAGE_FILE: file, NO_COLOR: '1' };
    const { stdout } = await run(process.execPath, [path.join(ROOT, 'cli/kani.mjs'), '/usage', '7d'], { env });
    assert.match(stdout, /per 6 hours · last 7 days/);
    assert.match(stdout, /today 42/);
    const bad = await run(process.execPath, [path.join(ROOT, 'cli/kani.mjs'), '/usage', 'week'], { env });
    assert.match(bad.stdout, /Unknown range week/);
    await run(process.execPath, [path.join(ROOT, 'cli/kani.mjs'), '/usage', 'clear'], { env });
    assert.deepEqual(await readUsage(file), []);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
