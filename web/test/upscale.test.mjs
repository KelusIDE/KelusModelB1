import assert from 'node:assert/strict';
import test from 'node:test';
import { crop, enlarge, place, rgbaOf, tiles } from '../src/pixelsUpscale.mjs';

test('bicubic enlargement matches PyTorch (align_corners=False, a = -0.75, clamped)', () => {
  const plane = [-0.9, 0.2, 0.7, 0.4, -0.3, 0.95];
  const out = enlarge(Float32Array.from([...plane, ...plane, ...plane]), 2, 3, 4);
  const row = Array.from(out.subarray(3 * 12, 4 * 12));
  // torch.nn.functional.interpolate(..., scale_factor=4, mode='bicubic', align_corners=False).clamp(-1, 1), row 3
  const torch = [-0.481132, -0.463941, -0.392277, -0.319666, -0.22745, -0.082628, 0.132709, 0.346979, 0.542275, 0.71423, 0.845375, 0.874712];
  row.forEach((value, i) => assert.ok(Math.abs(value - torch[i]) < 1e-5, `${i}: ${value} vs ${torch[i]}`));
  assert.equal(out.length, 3 * 8 * 12);
});

test('a flat picture stays flat when enlarged', () => {
  const out = enlarge(new Float32Array(3 * 5 * 7).fill(0.25), 5, 7, 4);
  assert.ok(out.every(v => Math.abs(v - 0.25) < 1e-6));
});

test('2 x 2 tiles with context cover the picture exactly once', () => {
  const H = 10, W = 14, picture = Float32Array.from({ length: 3 * H * W }, (_, i) => i), out = new Float32Array(picture.length);
  const plan = tiles(H, W, 3);
  assert.equal(plan.length, 4);
  for (const tile of plan) {
    assert.ok(tile.a <= tile.r0 && tile.b >= tile.r1 && tile.l <= tile.c0 && tile.r >= tile.c1);
    place(out, H, W, tile, crop(picture, H, W, tile), 1);
  }
  assert.deepEqual(out, picture);
});

test('upscaled tiles land at 4x positions', () => {
  const h = 4, w = 6, s = 4, H = h * s, W = w * s, out = new Float32Array(3 * H * W).fill(NaN);
  for (const tile of tiles(h, w, 2)) {
    const th = (tile.b - tile.a) * s, tw = (tile.r - tile.l) * s, piece = new Float32Array(3 * th * tw);
    for (let c = 0; c < 3; c++) for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) piece[c * th * tw + y * tw + x] = (tile.a * s + y) * 1000 + tile.l * s + x;
    place(out, H, W, tile, piece, s);
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) assert.equal(out[y * W + x], y * 1000 + x);
});

test('planar pixels become opaque RGBA bytes', () => {
  assert.deepEqual(Array.from(rgbaOf(Float32Array.of(-1, 1, 0, 2), 1, 1)), [0, 255, 128, 255]);
});
