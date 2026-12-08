export function schedule(steps, min = 0.002, max = 80, rho = 7) {
  if (!Number.isInteger(steps) || steps < 2 || steps > 64) throw new Error('Use 2–64 diffusion steps.');
  return [...Array.from({ length: steps }, (_, i) => (max ** (1 / rho) + i / (steps - 1) * (min ** (1 / rho) - max ** (1 / rho))) ** rho), 0];
}

export function normalNoise(length, seed) {
  let state = seed >>> 0;
  const random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ state >>> 15, 1 | state);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const r = Math.sqrt(-2 * Math.log(Math.max(random(), 1e-10))), theta = 2 * Math.PI * random();
    out[i] = r * Math.cos(theta);
    if (i + 1 < length) out[i + 1] = r * Math.sin(theta);
  }
  return out;
}

// Heun sampler (Karras et al. 2022). churn > 0 adds fresh noise at each step with sigma between 0.05 and churnMax (their
// Algorithm 2). Kept to low sigmas it sharpens detail without changing what the picture shows. churn 0 = deterministic.
export async function integrate(initial, times, denoise, onStep = (_current, _total) => {}, { churn = 0, churnMax = 50, seed = 0 } = {}) {
  let x = initial.slice();
  const steps = times.length - 1;
  for (let i = 0; i < steps; i++) {
    const gamma = churn > 0 && times[i] >= 0.05 && times[i] <= churnMax ? Math.min(churn / steps, Math.SQRT2 - 1) : 0;
    const t = times[i] * (1 + gamma), next = times[i + 1], dt = next - t;
    if (gamma > 0) {
      const extra = normalNoise(x.length, (seed + 0x632be5ab * (i + 1)) >>> 0), scale = Math.sqrt(t * t - times[i] * times[i]) * 1.003;
      x = Float32Array.from(x, (v, j) => v + scale * extra[j]);
    }
    const clean = await denoise(x, t);
    const d = Float32Array.from(x, (v, j) => (v - clean[j]) / t);
    const candidate = Float32Array.from(x, (v, j) => v + dt * d[j]);
    if (next > 0) {
      const corrected = await denoise(candidate, next);
      x = Float32Array.from(x, (v, j) => v + dt * (d[j] + (candidate[j] - corrected[j]) / next) / 2);
    } else x = candidate;
    onStep(i + 1, times.length - 1);
  }
  if (!x.every(Number.isFinite)) throw new Error('The image model produced invalid pixels. Try another seed.');
  return x;
}

export function rgba(pixels, size) {
  const plane = size * size, out = new Uint8ClampedArray(plane * 4);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.round((Math.max(-1, Math.min(1, pixels[c * plane + i])) + 1) * 127.5);
    out[i * 4 + 3] = 255;
  }
  return out;
}
