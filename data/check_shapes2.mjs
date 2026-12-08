// Builds every shape program in a Shape 2 data file with the real mesher, in parallel, and writes the file again
// without rows whose program fails (each failure is listed). Soft blocks are meshed coarsely here: this checks that a
// program builds, not how fine it looks.
//     node data/check_shapes2.mjs data/shapes2-v1.jsonl [--write] [--workers 8]
import { readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const here = path.dirname(fileURLToPath(import.meta.url));
const FENCE = /```[ \t]*shape[^\n]*\n([\s\S]*?)(?:```|$)/;

if (isMainThread && process.argv[2] === '--grade') {
  // node data/check_shapes2.mjs --grade replies.json out.json: build each reply's program, report what came out
  const Module = (await import(path.join(here, '../web/node_modules/manifold-3d/manifold.js'))).default;
  const { createEngine } = await import(path.join(here, '../web/src/shape/engine.mjs'));
  const engine = await createEngine(Module);
  const rows = JSON.parse(readFileSync(process.argv[3], 'utf8'));
  for (const row of rows) {
    const program = FENCE.exec(row.reply ?? '')?.[1] ?? null;
    row.program = program;
    if (!program) { row.built = false; continue; }
    try {
      const result = engine.run(program, { detail: 2.5, simplify: 0 });
      row.built = result.info.watertight;
      row.materials = result.layers.map(layer => ({ name: layer.name, color: layer.material.color, finish: layer.material.finish }));
      row.label = /^#\s*(.+)$/m.exec(program)?.[1]?.trim() ?? null;
      row.mat_lines = program.split('\n').filter(line => line.startsWith('mat '));
    } catch (error) {
      row.built = false;
      row.error = String(error.message).slice(0, 160);
    }
  }
  writeFileSync(process.argv[4], JSON.stringify(rows, null, 1));
} else if (isMainThread) {
  const args = process.argv.slice(2);
  const file = args[0], write = args.includes('--write');
  const workers = Number(args[args.indexOf('--workers') + 1]) || Math.max(1, cpus().length - 2);
  const lines = readFileSync(file, 'utf8').split('\n').filter(Boolean);
  const jobs = [];
  lines.forEach((line, index) => {
    const row = JSON.parse(line);
    row.messages.forEach((message, turn) => {
      const program = message.role === 'assistant' ? FENCE.exec(message.content)?.[1] : null;
      if (program) jobs.push({ index, turn, program });
    });
  });
  const started = Date.now();
  const results = await Promise.all(Array.from({ length: workers }, (_, w) => new Promise((resolve, reject) => {
    const worker = new Worker(fileURLToPath(import.meta.url), { workerData: jobs.filter((_, i) => i % workers === w) });
    worker.on('message', resolve);
    worker.on('error', reject);
  })));
  const failed = results.flat();
  const bad = new Set(failed.map(f => f.index));
  for (const f of failed.slice(0, 40)) console.log(`row ${f.index + 1}: ${f.error}`);
  console.log(JSON.stringify({ programs: jobs.length, failed: failed.length, rows_dropped: bad.size, seconds: Math.round((Date.now() - started) / 1000) }));
  if (write) writeFileSync(file, lines.filter((_, i) => !bad.has(i)).map(l => l + '\n').join(''));
} else {
  const Module = (await import(path.join(here, '../web/node_modules/manifold-3d/manifold.js'))).default;
  const { createEngine } = await import(path.join(here, '../web/src/shape/engine.mjs'));
  const engine = await createEngine(Module);
  const failed = [];
  for (const job of workerData) {
    try {
      const result = engine.run(job.program, { detail: 2.5, simplify: 0 });
      if (!result.info.watertight) throw new Error('not watertight');
    } catch (error) {
      failed.push({ index: job.index, turn: job.turn, error: String(error.message).slice(0, 160) });
    }
  }
  parentPort.postMessage(failed);
}
