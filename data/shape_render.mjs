// Draws meshes to a PNG contact sheet with a small software renderer, so a person can look at what a shape program made.
//     node data/shape_render.mjs programs.json out.png [columns]     programs.json: [{"name": ..., "program": ...}]
import { readFileSync, writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const Module = (await import(path.join(here, '../web/node_modules/manifold-3d/manifold.js'))).default;
const { createEngine } = await import(path.join(here, '../web/src/shape/engine.mjs'));

function crc32(bytes) {
  let c, crc = 0xffffffff;
  for (let n = 0; n < bytes.length; n++) { c = (crc ^ bytes[n]) & 0xff; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crc = (crc >>> 8) ^ c; }
  return (crc ^ 0xffffffff) >>> 0;
}

function png(width, height, rgb) {
  const raw = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++) { raw[y * (width * 3 + 1)] = 0; rgb.copy(raw, y * (width * 3 + 1) + 1, y * width * 3, (y + 1) * width * 3); }
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data]), length = Buffer.alloc(4), crc = Buffer.alloc(4);
    length.writeUInt32BE(data.length); crc.writeUInt32BE(crc32(body));
    return Buffer.concat([length, body, crc]);
  };
  const head = Buffer.alloc(13); head.writeUInt32BE(width, 0); head.writeUInt32BE(height, 4); head[8] = 8; head[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', deflateSync(raw, { level: 6 })), chunk('IEND', Buffer.alloc(0))]);
}

export function draw(mesh, sheet, sheetWidth, left, top, size, yaw = -0.65, tilt = 0.5) {
  const { vertices, triangles } = mesh;
  const n = vertices.length / 3, sx = new Float32Array(n), sy = new Float32Array(n), sz = new Float32Array(n);
  const cy = Math.cos(yaw), sn = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = vertices[i * 3], y = vertices[i * 3 + 1], z = vertices[i * 3 + 2];
    const a = x * cy - y * sn, b = x * sn + y * cy;
    sx[i] = a; sy[i] = -(z * ct + b * st); sz[i] = b * ct - z * st;
    minX = Math.min(minX, a); maxX = Math.max(maxX, a); minY = Math.min(minY, sy[i]); maxY = Math.max(maxY, sy[i]);
  }
  const scale = (size - 16) / Math.max(maxX - minX, maxY - minY, 1e-6);
  const offX = left + (size - (maxX - minX) * scale) / 2, offY = top + (size - (maxY - minY) * scale) / 2;
  const depth = new Float32Array(size * size).fill(Infinity);
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    const ax = (sx[a] - minX) * scale + offX, ay = (sy[a] - minY) * scale + offY;
    const bx = (sx[b] - minX) * scale + offX, by = (sy[b] - minY) * scale + offY;
    const cx = (sx[c] - minX) * scale + offX, cy2 = (sy[c] - minY) * scale + offY;
    const area = (bx - ax) * (cy2 - ay) - (by - ay) * (cx - ax);
    if (area === 0) continue;
    // Shading from the 3D normal in view space.
    const ux = sx[b] - sx[a], uy = sy[b] - sy[a], uz = sz[b] - sz[a], vx = sx[c] - sx[a], vy = sy[c] - sy[a], vz = sz[c] - sz[a];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const length = Math.hypot(nx, ny, nz) || 1; nx /= length; ny /= length; nz /= length;
    if (nz > 0) { nx = -nx; ny = -ny; nz = -nz; }
    const light = Math.max(0, -nx * 0.45 + -ny * 0.6 + -nz * 0.66), fill = Math.max(0, nx * 0.5 + -nz * 0.25);
    const shade = 0.22 + 0.68 * light + 0.18 * fill;
    const x0 = Math.max(left, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(left + size - 1, Math.ceil(Math.max(ax, bx, cx)));
    const y0 = Math.max(top, Math.floor(Math.min(ay, by, cy2))), y1 = Math.min(top + size - 1, Math.ceil(Math.max(ay, by, cy2)));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const w0 = ((bx - x) * (cy2 - y) - (by - y) * (cx - x)) / area, w1 = ((cx - x) * (ay - y) - (cy2 - y) * (ax - x)) / area, w2 = 1 - w0 - w1;
      if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001) continue;
      const d = w0 * sz[a] + w1 * sz[b] + w2 * sz[c], index = (y - top) * size + (x - left);
      if (d >= depth[index]) continue;
      depth[index] = d;
      const at = (y * sheetWidth + x) * 3;
      sheet[at] = Math.min(255, 235 * shade); sheet[at + 1] = Math.min(255, 196 * shade); sheet[at + 2] = Math.min(255, 150 * shade);
    }
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const [, , input, output, columnArg] = process.argv;
  const programs = JSON.parse(readFileSync(input, 'utf8'));
  const engine = await createEngine(Module);
  const columns = Number(columnArg ?? 6), cell = 240;
  const rows = Math.ceil(programs.length / columns), width = columns * cell, height = rows * cell;
  const sheet = Buffer.alloc(width * height * 3, 0);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) { const at = (y * width + x) * 3, odd = (Math.floor(x / cell) + Math.floor(y / cell)) % 2; sheet[at] = sheet[at + 1] = sheet[at + 2] = odd ? 30 : 38; }
  programs.forEach((item, index) => {
    const left = (index % columns) * cell, top = Math.floor(index / columns) * cell;
    try {
      const mesh = engine.run(item.program, { detail: 0.8 });
      draw(mesh, sheet, width, left, top, cell);
      console.log(`${index + 1}\t${Math.floor(index / columns) + 1},${index % columns + 1}\t${item.name}\t${mesh.info.parts} part(s)\t${mesh.info.triangles} tri\t${mesh.info.size.map(v => v.toFixed(0)).join('x')}`);
    } catch (error) {
      console.log(`${index + 1}\t${item.name}\tFAILED ${error.message}`);
    }
  });
  writeFileSync(output, png(width, height, sheet));
}
