// Builds shape programs with the real mesher and reports what came out. Nothing here runs anything but the shape language.
//
//     node data/check_shapes.mjs data/shapes-v1.jsonl             every program in a training file must build
//     node data/check_shapes.mjs --grade replies.json out.json    grades a model's replies against reference programs
//
// A graded reply passes when its program builds into a watertight solid, it names the right kind of object, it looks like
// the reference (the same volume-overlap test at every size, after both are scaled into the same box), and any size the
// request gave is within 10%. Overlap is compared with what that kind of object scores against itself.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const Module = (await import(path.join(here, '../web/node_modules/manifold-3d/manifold.js'))).default;
const { createEngine } = await import(path.join(here, '../web/src/shape/engine.mjs'));
const engine = await createEngine(Module);

const FENCE = /```[ \t]*shape[^\n]*\n([\s\S]*?)(?:```|$)/;
export const programOf = text => FENCE.exec(text)?.[1] ?? null;

// Solid or not at each point of a grid, by counting surface crossings along Z.
function occupancy({ vertices, triangles }, grid = 28) {
  let min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vertices.length; i += 3) for (let k = 0; k < 3; k++) { min[k] = Math.min(min[k], vertices[i + k]); max[k] = Math.max(max[k], vertices[i + k]); }
  const size = max.map((v, k) => Math.max(v - min[k], 1e-6));
  const cell = i => (i + 0.5) / grid;
  const crossings = Array.from({ length: grid * grid }, () => []);
  for (let t = 0; t < triangles.length; t += 3) {
    const ax = (vertices[triangles[t] * 3] - min[0]) / size[0], ay = (vertices[triangles[t] * 3 + 1] - min[1]) / size[1], az = (vertices[triangles[t] * 3 + 2] - min[2]) / size[2];
    const bx = (vertices[triangles[t + 1] * 3] - min[0]) / size[0], by = (vertices[triangles[t + 1] * 3 + 1] - min[1]) / size[1], bz = (vertices[triangles[t + 1] * 3 + 2] - min[2]) / size[2];
    const cx = (vertices[triangles[t + 2] * 3] - min[0]) / size[0], cy = (vertices[triangles[t + 2] * 3 + 1] - min[1]) / size[1], cz = (vertices[triangles[t + 2] * 3 + 2] - min[2]) / size[2];
    const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (Math.abs(area) < 1e-12) continue;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx) * grid)), x1 = Math.min(grid - 1, Math.ceil(Math.max(ax, bx, cx) * grid));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy) * grid)), y1 = Math.min(grid - 1, Math.ceil(Math.max(ay, by, cy) * grid));
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
      const px = cell(x), py = cell(y);
      const w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area, w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area, w2 = 1 - w0 - w1;
      if (w0 < 0 || w1 < 0 || w2 < 0) continue;
      crossings[x * grid + y].push(w0 * az + w1 * bz + w2 * cz);
    }
  }
  const filled = new Uint8Array(grid * grid * grid);
  crossings.forEach((list, column) => {
    list.sort((a, b) => a - b);
    for (let i = 0; i + 1 < list.length; i += 2) {
      for (let z = Math.max(0, Math.ceil(list[i] * grid - 0.5)); z < grid && cell(z) < list[i + 1]; z++) filled[column * grid + z] = 1;
    }
  });
  return filled;
}

function overlap(a, b) {
  let both = 0, either = 0;
  for (let i = 0; i < a.length; i++) { if (a[i] && b[i]) both++; if (a[i] || b[i]) either++; }
  return either ? both / either : 0;
}

function close(have, want, tolerance = 0.1) {
  return Math.abs(have - want) <= want * tolerance + 0.5;
}

function sizeChecks(asked, reference, info, direct) {
  // Only sizes the reference itself meets count, since "wide" can mean a mug's body rather than its handle.
  // Requests written by hand have no reference at that size, so `direct` measures the reply itself.
  const checks = {};
  const across = s => Math.max(s[0], s[1]);
  for (const label of ['tall', 'wide', 'long']) {
    const want = asked?.[label];
    if (want === undefined) continue;
    if (direct) { checks[label] = close(label === 'tall' ? info.size[2] : across(info.size), want); continue; }
    if (close(reference.size[2], want, 0.03)) checks[label] = close(info.size[2], want);
    else if (close(across(reference.size), want, 0.03)) checks[label] = close(across(info.size), want);
  }
  return checks;
}

function grade(row, reference, referenceFill) {
  const program = programOf(row.reply ?? '');
  const out = { kind: row.kind, prompt: row.prompt, program, builds: false, kindRight: false, overlap: 0, sizes: {}, passed: false };
  if (program === null) { out.error = 'no shape block'; return out; }
  out.kindRight = program.split('\n')[0].trim().toLowerCase() === row.firstLine.toLowerCase();
  try {
    const mesh = engine.run(program, { detail: 1 });
    out.builds = mesh.info.watertight;
    out.info = { size: mesh.info.size, parts: mesh.info.parts, triangles: mesh.info.triangles };
    out.overlap = Number(overlap(occupancy(mesh), referenceFill).toFixed(3));
    out.sizes = sizeChecks(row.asked, reference.info, mesh.info, row.group === 'fresh' || row.group === 'final');
    out.partsRight = mesh.info.parts <= reference.info.parts;
  } catch (error) {
    out.error = error.message;
  }
  out.looksRight = out.overlap >= (row.need ?? 0.6);
  out.passed = out.builds && out.kindRight && out.looksRight && out.partsRight !== false && Object.values(out.sizes).every(Boolean);
  return out;
}

if (process.argv[2] === '--grade') {
  const [, , , input, output] = process.argv;
  const rows = JSON.parse(readFileSync(input, 'utf8'));
  const results = rows.map(row => {
    if (!row.reference) return { kind: row.kind, prompt: row.prompt, reply: row.reply, group: row.group };
    const reference = engine.run(row.reference, { detail: 1 });
    const firstLine = row.reference.split('\n')[0].trim();
    return { group: row.group, ...grade({ ...row, firstLine }, reference, occupancy(reference)) };
  });
  writeFileSync(output, JSON.stringify(results, null, 1));
} else if (process.argv[2]) {
  const started = Date.now();
  const lines = readFileSync(process.argv[2], 'utf8').split('\n').filter(Boolean);
  const failed = new Map(), seen = new Set();
  let built = 0, slowest = 0, slowestRow = '', triangles = 0, tokensEstimate = 0;
  for (const line of lines) {
    const row = JSON.parse(line);
    for (const message of row.messages) {
      if (message.role !== 'assistant') continue;
      const program = programOf(message.content);
      if (program === null) continue;
      // Size lines only rescale a finished mesh, so programs that differ only there need one build.
      const body = program.split('\n').filter(line => !/^(fit|scale) /.test(line)).join('\n');
      if (seen.has(body)) continue;
      seen.add(body);
      tokensEstimate = Math.max(tokensEstimate, program.length);
      const start = Date.now();
      try {
        const mesh = engine.run(program, { detail: 1.2 });
        built++;
        triangles = Math.max(triangles, mesh.info.triangles);
      } catch (error) {
        const key = `${row.kind}: ${error.message.replace(/-?\d+(\.\d+)?/g, 'N')}`;
        if (!failed.has(key)) failed.set(key, program);
      }
      if (Date.now() - start > slowest) { slowest = Date.now() - start; slowestRow = row.kind; }
    }
  }
  console.log(`${built} of ${seen.size} different programs built in ${Math.round((Date.now() - started) / 1000)} s; slowest ${slowest} ms (${slowestRow}); most triangles ${triangles}; longest program ${tokensEstimate} characters`);
  for (const [key, program] of failed) console.log('FAILED', key, '\n' + program.split('\n').slice(0, 6).join('\n'));
  process.exitCode = failed.size ? 1 : 0;
}
