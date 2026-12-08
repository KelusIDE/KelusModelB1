// Kani Shape 2 previews: builds painted shape programs and draws them in colour (smooth normals, a simple metal/rough
// light model with a sky reflection) to a PNG contact sheet, and can write each one as .glb. No browser, no GPU.
//     node data/shape2_render.mjs programs.json out.png [columns] [--glb folder]
//     programs.json: [{"name": ..., "program": ...}]
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { deflateSync } from 'node:zlib';

const here = path.dirname(fileURLToPath(import.meta.url));
const Module = (await import(path.join(here, '../web/node_modules/manifold-3d/manifold.js'))).default;
const { createEngine, toShaded, toGlb } = await import(path.join(here, '../web/src/shape/engine.mjs'));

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

const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
const toLinear = c => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = c => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

export function drawPainted(result, sheet, sheetWidth, left, top, size, yaw = -0.75, tilt = 0.42) {
  const layers = result.layers?.length ? result.layers
    : [{ material: { color: '#b9bcc2', metal: 0, rough: 0.45, alpha: 1 }, vertices: result.vertices, triangles: result.triangles }];
  const cy = Math.cos(yaw), sn = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
  const view = (x, y, z) => { const a = x * cy - y * sn, b = x * sn + y * cy; return [a, -(z * ct + b * st), b * ct - z * st]; };
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const shaded = layers.map(layer => {
    const { positions, normals } = toShaded(layer, 40);
    const p = new Float32Array(positions.length), q = new Float32Array(normals.length);
    for (let i = 0; i < positions.length; i += 3) {
      const v = view(positions[i], positions[i + 1], positions[i + 2]), w = view(normals[i], normals[i + 1], normals[i + 2]);
      p.set(v, i); q.set(w, i);
      minX = Math.min(minX, v[0]); maxX = Math.max(maxX, v[0]); minY = Math.min(minY, v[1]); maxY = Math.max(maxY, v[1]);
    }
    return { p, q, material: layer.material };
  });
  const scale = (size - 16) / Math.max(maxX - minX, maxY - minY, 1e-6);
  const offX = left + (size - (maxX - minX) * scale) / 2, offY = top + (size - (maxY - minY) * scale) / 2;
  const depth = new Float32Array(size * size).fill(Infinity);
  const sun = [-0.45, -0.62, -0.64], sunLength = Math.hypot(...sun), L = sun.map(v => -v / sunLength);  // towards the light
  // Opaque layers first, see-through ones blended over them afterwards.
  const order = shaded.slice().sort((a, b) => (a.material.alpha ?? 1) < 1 ? 1 : (b.material.alpha ?? 1) < 1 ? -1 : 0);
  for (const { p, q, material } of order) {
    const base = rgb(material.color).map(toLinear), metal = material.metal ?? 0, rough = Math.max(material.rough ?? 0.5, 0.04);
    const alpha = material.alpha ?? 1, glow = material.glow ? rgb(material.glow).map(toLinear) : [0, 0, 0];
    const diffuse = base.map(c => c * (1 - metal)), specular = base.map(c => 0.04 * (1 - metal) + c * metal);
    const shininess = 2 / (rough * rough) - 2;
    for (let t = 0; t < p.length; t += 9) {
      const ax = (p[t] - minX) * scale + offX, ay = (p[t + 1] - minY) * scale + offY;
      const bx = (p[t + 3] - minX) * scale + offX, by = (p[t + 4] - minY) * scale + offY;
      const cx = (p[t + 6] - minX) * scale + offX, cy2 = (p[t + 7] - minY) * scale + offY;
      const area = (bx - ax) * (cy2 - ay) - (by - ay) * (cx - ax);
      if (area === 0) continue;
      const x0 = Math.max(left, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(left + size - 1, Math.ceil(Math.max(ax, bx, cx)));
      const y0 = Math.max(top, Math.floor(Math.min(ay, by, cy2))), y1 = Math.min(top + size - 1, Math.ceil(Math.max(ay, by, cy2)));
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const w0 = ((bx - x) * (cy2 - y) - (by - y) * (cx - x)) / area, w1 = ((cx - x) * (ay - y) - (cy2 - y) * (ax - x)) / area, w2 = 1 - w0 - w1;
        if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001) continue;
        const d = w0 * p[t + 2] + w1 * p[t + 5] + w2 * p[t + 8], index = (y - top) * size + (x - left);
        if (d >= depth[index]) continue;
        let nx = w0 * q[t] + w1 * q[t + 3] + w2 * q[t + 6], ny = w0 * q[t + 1] + w1 * q[t + 4] + w2 * q[t + 7], nz = w0 * q[t + 2] + w1 * q[t + 5] + w2 * q[t + 8];
        const length = Math.hypot(nx, ny, nz) || 1; nx /= length; ny /= length; nz /= length;
        if (nz > 0) { nx = -nx; ny = -ny; nz = -nz; }  // face the camera (looking along +z)
        const V = [0, 0, -1];
        const ndl = Math.max(0, nx * L[0] + ny * L[1] + nz * L[2]);
        const H = [L[0] + V[0], L[1] + V[1], L[2] + V[2]], hl = Math.hypot(...H);
        const ndh = Math.max(0, (nx * H[0] + ny * H[1] + nz * H[2]) / hl);
        const spec = ndl > 0 ? ((shininess + 8) / 8) * ndh ** shininess : 0;
        // reflection of a sky gradient (up is -y on screen) for metals and gloss
        const rdotn = V[0] * nx + V[1] * ny + V[2] * nz, ry = V[1] - 2 * rdotn * ny;
        const sky = 0.35 + 0.65 * Math.max(0, Math.min(1, 0.5 - ry * 0.5));
        const fresnel = 0.04 + 0.96 * (1 - Math.abs(nz)) ** 5;
        const out = [0, 1, 2].map(k => {
          const ambient = diffuse[k] * (0.28 + 0.12 * (0.5 - ny * 0.5));
          const env = (specular[k] + (1 - specular[k]) * fresnel * (1 - metal) * 0.5) * sky * (1 - rough * 0.85);
          return ambient + diffuse[k] * ndl * 0.85 + specular[k] * spec * 0.6 * (1 - rough) + env + glow[k];
        });
        const at = (y * sheetWidth + x) * 3;
        for (let k = 0; k < 3; k++) {
          const value = Math.min(1, toSrgb(Math.min(1, out[k] / (1 + out[k] * 0.15)))) * 255;
          sheet[at + k] = alpha < 1 ? sheet[at + k] * (1 - alpha) + value * alpha : value;
        }
        if (alpha >= 1) depth[index] = d;
      }
    }
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const args = process.argv.slice(2);
  const glbAt = args.indexOf('--glb');
  const glbFolder = glbAt >= 0 ? args.splice(glbAt, 2)[1] : null;
  const [input, output, columnArg] = args;
  const programs = JSON.parse(readFileSync(input, 'utf8'));
  const engine = await createEngine(Module);
  const views = (process.env.VIEWS ?? '0.65').split(',').map(Number);  // yaw angles; 0.65 = from the front left (front is -Y)
  const columns = Number(columnArg ?? 4) * views.length, cell = 360;
  const rows = Math.ceil(programs.length * views.length / columns), width = columns * cell, height = rows * cell;
  const sheet = Buffer.alloc(width * height * 3, 0);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const at = (y * width + x) * 3, shade = 62 + 40 * (1 - (y % cell) / cell);
    sheet[at] = shade; sheet[at + 1] = shade; sheet[at + 2] = shade + 6;
  }
  if (glbFolder) mkdirSync(glbFolder, { recursive: true });
  programs.forEach((item, index) => {
    try {
      const started = Date.now();
      const result = engine.run(item.program, { detail: 0.7 });
      views.forEach((yaw, v) => {
        const slot = index * views.length + v;
        drawPainted(result, sheet, width, (slot % columns) * cell, Math.floor(slot / columns) * cell, cell, yaw);
      });
      if (glbFolder) writeFileSync(path.join(glbFolder, `${String(index + 1).padStart(3, '0')}-${item.name.replace(/[^a-z0-9]+/gi, '-')}.glb`), toGlb(result, { name: item.name }));
      console.log(`${index + 1}\t${item.name}\t${result.info.materials} materials\t${result.info.triangles} tri\t${result.info.size.map(v => v.toFixed(0)).join('x')} mm\t${Date.now() - started} ms`);
    } catch (error) {
      console.log(`${index + 1}\t${item.name}\tFAILED ${error.message}`);
    }
  });
  writeFileSync(output, png(width, height, sheet));
}
