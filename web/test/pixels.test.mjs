import test from 'node:test';
import assert from 'node:assert/strict';
import { schedule, normalNoise, integrate, rgba } from '../src/pixelsMath.mjs';

test('EDM schedule descends from 80 through 0.002 to zero', () => {
  const times = schedule(32);
  assert.equal(times.length, 33);
  assert.ok(Math.abs(times[0] - 80) < 1e-10);
  assert.ok(Math.abs(times[31] - 0.002) < 1e-10);
  assert.equal(times[32], 0);
  assert.ok(times.slice(1).every((v, i) => v < times[i]));
  for (const invalid of [0, 1, 2.5, Infinity, 65]) assert.throws(() => schedule(invalid));
});

test('seeded noise repeats, varies with seed, and approximates standard normal', () => {
  const a = normalNoise(10000, 42), b = normalNoise(10000, 42), c = normalNoise(10000, 43);
  assert.deepEqual(a, b); assert.notDeepEqual(a, c);
  const mean = a.reduce((s, v) => s + v, 0) / a.length;
  const variance = a.reduce((s, v) => s + (v - mean) ** 2, 0) / a.length;
  assert.ok(Math.abs(mean) < 0.04 && Math.abs(variance - 1) < 0.06);
});

test('Heun makes two evaluations except at zero, reports every completed step', async () => {
  const calls = [], progress = [];
  const out = await integrate(Float32Array.of(80), schedule(4), async (x, t) => {
    calls.push(t); return Float32Array.of(0);
  }, (n, total) => progress.push([n, total]));
  assert.equal(calls.length, 7); assert.ok(calls.every(t => t > 0));
  assert.ok(Math.abs(out[0]) < 1e-5);
  assert.deepEqual(progress, [[1, 4], [2, 4], [3, 4], [4, 4]]);
});

test('generation failures propagate and invalid pixels are rejected', async () => {
  await assert.rejects(integrate(Float32Array.of(1), schedule(2), async () => { throw Error('device lost'); }), /device lost/);
  await assert.rejects(integrate(Float32Array.of(1), schedule(2), async () => Float32Array.of(NaN)), /invalid pixels/);
});

test('NCHW floats become clamped RGB pixels with opaque alpha', () => {
  assert.deepEqual([...rgba(Float32Array.of(-2, 0, 2), 1)], [0, 128, 255, 255]);
});
