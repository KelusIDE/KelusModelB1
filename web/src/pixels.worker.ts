import * as ort from '../node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs';
import mjs from '../node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs?url';
import { BOS, EOS, Model, enableKernels, loadWeights } from '../../site/b1.js';
import { otterStates } from './otterStates.mjs';
import { cleanPrompt, promptProblem } from './pixelsPrompt.mjs';
import { integrate, normalNoise, schedule } from './pixelsMath.mjs';
import { crop, enlarge, place, rgbaOf, sharpenRgba, tiles } from './pixelsUpscale.mjs';

// Kani Pixels v4: Kani Otter 4.13 (the chat model's own int8 weights, shared Cache Storage entry) reads the prompt
// with its first 16 blocks; the ONNX U-Net (kelus/export_pixels_v4.py) draws on WebGPU with classifier-free guidance.
// 1080p: v4 draws 64 x 112, Kani Pixels Upscalers 1 (kelus/export_pixels_sr.py) take it to 256 x 448 (sr1, diffusion)
// and 1024 x 1792 (sr2, in 2 x 2 tiles), and a canvas crops and scales that to 1920 x 1080.
// The Android app (mobile/vite.config.ts defines __PIXELS_APP__) fetches the picture models from the site and reads the
// Otter 4.13 copy bundled in the app, without caching a second copy of it.
declare const __PIXELS_APP__: boolean | undefined;
const APP = typeof __PIXELS_APP__ !== 'undefined' && __PIXELS_APP__;
const REMOTE = APP ? 'https://kani.kelus.org/' : self.location.href;
const BASE = new URL('/models/pixels-v4/', REMOTE);
const SR = new URL('/models/pixels-sr-1/', REMOTE);
const OTTER = new URL('/models/otter-4-13/', self.location.href).href;
const CACHE = 'kani-pixels-v4', SR_CACHE = 'kani-pixels-sr-1';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { mjs: new URL(mjs, self.location.href).href,
  wasm: new URL('/models/onnxruntime-web-1.31.0-dev.20260914/ort-wasm-simd-threaded.asyncify.wasm', REMOTE).href };
const post = (data: unknown) => self.postMessage(data);
type Session = Awaited<ReturnType<typeof ort.InferenceSession.create>>;
type Manifest = { kind: string; size: number; guidance: number; churn?: number; churn_max?: number; weights_sha256: string; weights_bytes: number; graph?: string;
  text_encoder: { model: string; layers: number; width: number; max_tokens: number; source_checkpoint_sha256: string } };
type Part = { graph: string; weights: string; weights_sha256: string; weights_bytes: number; scale: number };
type SrManifest = { kind: string; sr1: Part & { aug: number; sample_steps: number; sigma_min: number; sigma_max: number; churn?: number; churn_max?: number }; sr2: Part;
  unsharp?: { amount: number; sigma: number } };
type Phase = 'download' | 'reader' | 'upscaler';
let session: Session | null = null, sr1: Session | null = null, sr2: Session | null = null;
let otter: any = null, manifest: Manifest | null = null, srManifest: SrManifest | null = null, empty: Float32Array | null = null;
let busy = false;
for (const old of ['kani-pixels-v3']) caches.delete(old).catch(() => {});

// Streams a download of exactly `total` bytes, reporting progress under `phase` (offset/sum let several files share one bar).
async function streamed(response: Response, total: number, phase: Phase, offset = 0, sum = total): Promise<Uint8Array> {
  if (!response.ok || !response.body) throw new Error(`Image model download failed (${response.status}).`);
  const bytes = new Uint8Array(total), reader = response.body.getReader();
  let received = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    if (received + value.length > bytes.length) { await reader.cancel(); throw new Error('Image model size mismatch.'); }
    bytes.set(value, received); received += value.length;
    post({ type: 'progress', phase, current: offset + received, total: sum });
  }
  if (received !== bytes.length) throw new Error('The image model download was incomplete. Please try again.');
  return bytes;
}

// Weights from Cache Storage, or downloaded and checked against their SHA-256 before they are cached.
async function verified(base: URL, file: string, sha: string, size: number, cacheName: string, phase: Phase, offset = 0, sum = size) {
  const url = new URL(`${file}?v=${sha}`, base).href;
  let cache: Cache | null = null;
  try { cache = await caches.open(cacheName); } catch {}
  const cached = await cache?.match(url);
  const bytes = cached ? new Uint8Array(await cached.arrayBuffer()) : await streamed(await fetch(new URL(file, base)), size, phase, offset, sum);
  const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>))].map(v => v.toString(16).padStart(2, '0')).join('');
  if (digest !== sha) {
    await cache?.delete(url);
    throw new Error('Image weights failed verification. Generate again to download a fresh copy.');
  }
  if (!cached) await cache?.put(url, new Response(bytes as Uint8Array<ArrayBuffer>)).catch(() => {});
  return bytes;
}

async function loadOtter() {
  if (otter) return;
  const response = await fetch(OTTER + 'b1.json');
  if (!response.ok) throw new Error('The prompt reader could not be loaded.');
  const info = await response.json();
  if (info.source_checkpoint_sha256 !== manifest!.text_encoder.source_checkpoint_sha256) throw new Error('The prompt reader does not match this image model.');
  const fetcher = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const result = await fetch(input, init);
    return new Response(await streamed(result, info.bytes, 'reader') as Uint8Array<ArrayBuffer>);
  }) as typeof fetch;
  // In the app the weights are a local file, so skip loadWeights' cache (no weights_sha256 = no cached copy).
  const weights = await loadWeights(OTTER, APP ? { ...info, weights_sha256: undefined } : info, APP ? fetch : fetcher);
  await enableKernels();
  otter = new Model(info, weights);
  empty = otterStates(otter, [BOS, EOS], manifest!.text_encoder.layers);
}

const create = (base: URL, graph: string, weights: string, data: Uint8Array) => ort.InferenceSession.create(new URL(graph, base).href, {
  executionProviders: ['webgpu'], externalData: [{ path: weights, data }], graphOptimizationLevel: 'all',
});

async function load() {
  if (session && otter) return;
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu || !await gpu.requestAdapter()) throw new Error(APP ? 'Drawing pictures needs a GPU this phone does not offer to apps yet. Try kani.kelus.org/images in Chrome.' : 'Image generation needs WebGPU. Try an up-to-date Chrome or Edge browser with hardware acceleration enabled.');
  if (!manifest) {
    const response = await fetch(new URL('model.json', BASE), { cache: 'no-cache' });
    if (!response.ok) throw new Error('The image model manifest could not be loaded.');
    const next = await response.json() as Manifest;
    if (next.kind !== 'edm-unet-text' || next.size !== 64 || next.text_encoder?.model !== 'otter-4-13') throw new Error('Unsupported image checkpoint.');
    manifest = next;
  }
  const m = manifest;
  if (!session) {
    const bytes = await verified(BASE, 'denoiser.data', m.weights_sha256, m.weights_bytes, CACHE, 'download');
    post({ type: 'progress', phase: 'prepare', current: 0, total: 1 });
    await loadOtter();
    session = await create(BASE, m.graph || 'denoiser.onnx', 'denoiser.data', bytes);
  }
  await loadOtter();
}

async function loadUpscalers() {
  if (sr1 && sr2) return;
  if (!srManifest) {
    const response = await fetch(new URL('model.json', SR), { cache: 'no-cache' });
    if (!response.ok) throw new Error('The upscaler manifest could not be loaded.');
    const next = await response.json() as SrManifest;
    if (next.kind !== 'pixels-sr' || next.sr1?.scale !== 4 || next.sr2?.scale !== 4) throw new Error('Unsupported upscaler checkpoint.');
    srManifest = next;
  }
  const { sr1: one, sr2: two } = srManifest, sum = one.weights_bytes + two.weights_bytes;
  const first = await verified(SR, one.weights, one.weights_sha256, one.weights_bytes, SR_CACHE, 'upscaler', 0, sum);
  const second = await verified(SR, two.weights, two.weights_sha256, two.weights_bytes, SR_CACHE, 'upscaler', one.weights_bytes, sum);
  post({ type: 'progress', phase: 'prepare-upscaler', current: 0, total: 1 });
  sr1 = await create(SR, one.graph, one.weights, first);
  sr2 = await create(SR, two.graph, two.weights, second);
}

const free = (output: Record<string, any>) => Object.values(output).forEach((value: any) => value.dispose());

// Kani Pixels v4 at height x width (64 x 64, or 64 x 112 for 16:9); planar [3, h, w] pixels in [-1, 1].
async function draw(prompt: string, seed: number, steps: number, height: number, width: number) {
  const m = manifest!, d = m.text_encoder.width;
  const ids = [BOS, ...otter.tokenizer.encode(prompt).slice(0, m.text_encoder.max_tokens), EOS];
  const words = otterStates(otter, ids, m.text_encoder.layers), tokens = ids.length;
  const states = new Float32Array(2 * tokens * d), keep = new Float32Array(2 * tokens);
  states.set(words, 0); states.set(empty!, tokens * d);
  keep.fill(1, 0, tokens); keep.fill(1, tokens, tokens + 2);
  const statesTensor = new ort.Tensor('float32', states, [2, tokens, d]), keepTensor = new ort.Tensor('float32', keep, [2, tokens]);
  const times = schedule(steps), n = 3 * height * width, guidance = m.guidance;
  const initial = normalNoise(n, seed);
  for (let i = 0; i < n; i++) initial[i] *= times[0];
  post({ type: 'progress', phase: 'generate', current: 0, total: steps });
  try {
    return await integrate(initial, times, async (x: Float32Array, sigma: number) => {
      const cin = 1 / Math.sqrt(sigma * sigma + 0.25), skip = 0.25 / (sigma * sigma + 0.25), cout = sigma * 0.5 * cin;
      const input = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) input[i] = input[i + n] = x[i] * cin;
      const image = new ort.Tensor('float32', input, [2, 3, height, width]);
      const noise = new ort.Tensor('float32', Float32Array.of(Math.log(sigma) / 4, Math.log(sigma) / 4), [2, 1]);
      const output = await session!.run({ image, noise, states: statesTensor, keep: keepTensor });
      try {
        const pred = await output.prediction.getData() as Float32Array;
        return Float32Array.from(x, (v, i) => skip * v + cout * (pred[i + n] + guidance * (pred[i] - pred[i + n])));
      } finally { image.dispose(); noise.dispose(); free(output); }
    }, (current: number, total: number) => post({ type: 'progress', phase: 'generate', current, total }), { churn: (m.churn ?? 0) * steps / 32, churnMax: m.churn_max ?? 50, seed }); // churn tuned at 32 steps: same noise per step at 16
  } finally { statesTensor.dispose(); keepTensor.dispose(); }
}

// sr1: diffusion x4 conditioned on the bicubic enlargement (plus a little noise, as in training).
async function sharpen(low: Float32Array, height: number, width: number, seed: number) {
  const part = srManifest!.sr1, H = height * 4, W = width * 4, n = 3 * H * W, steps = part.sample_steps;
  const up = enlarge(low, height, width, 4), extra = normalNoise(n, (seed ^ 0x5bd1e995) >>> 0);
  for (let i = 0; i < n; i++) up[i] += part.aug * extra[i];
  const lowTensor = new ort.Tensor('float32', up, [1, 3, H, W]), aug = new ort.Tensor('float32', Float32Array.of(part.aug), [1]);
  const times = schedule(steps, part.sigma_min, part.sigma_max), initial = normalNoise(n, (seed + 0x9e3779b9) >>> 0);
  for (let i = 0; i < n; i++) initial[i] *= times[0];
  post({ type: 'progress', phase: 'sharpen', current: 0, total: steps });
  try {
    const result = await integrate(initial, times, async (x: Float32Array, sigma: number) => {
      const cin = 1 / Math.sqrt(sigma * sigma + 0.25), skip = 0.25 / (sigma * sigma + 0.25), cout = sigma * 0.5 * cin;
      const image = new ort.Tensor('float32', Float32Array.from(x, v => v * cin), [1, 3, H, W]);
      const noise = new ort.Tensor('float32', Float32Array.of(Math.log(sigma) / 4), [1, 1]);
      const output = await sr1!.run({ image, noise, low: lowTensor, aug });
      try {
        const pred = await output.prediction.getData() as Float32Array;
        return Float32Array.from(x, (v, i) => skip * v + cout * pred[i]);
      } finally { image.dispose(); noise.dispose(); free(output); }
    }, (current: number, total: number) => post({ type: 'progress', phase: 'sharpen', current, total }), { churn: part.churn ?? 0, churnMax: part.churn_max ?? 50, seed: (seed ^ 0x27d4eb2d) >>> 0 });
    return (result as Float32Array).map((v: number) => Math.max(-1, Math.min(1, v)));
  } finally { lowTensor.dispose(); aug.dispose(); }
}

// sr2: fast x4 in 2 x 2 tiles with 32 pixels of context each (matches the whole-picture result to under one colour level).
async function enlargeTiles(picture: Float32Array, height: number, width: number) {
  const H = height * 4, W = width * 4, result = new Float32Array(3 * H * W), plan = tiles(height, width, 32);
  for (const [index, tile] of plan.entries()) {
    post({ type: 'progress', phase: 'enlarge', current: index, total: plan.length });
    const low = new ort.Tensor('float32', crop(picture, height, width, tile), [1, 3, tile.b - tile.a, tile.r - tile.l]);
    const output = await sr2!.run({ low });
    try { place(result, H, W, tile, await output.high.getData() as Float32Array); }
    finally { low.dispose(); free(output); }
  }
  return result;
}

// 1792 x 1024 (7:4) -> 1920 x 1080 (16:9): scale to 1920 wide and keep the middle 1080 rows.
async function to1080(pixels: Float32Array, height: number, width: number) {
  const source = new OffscreenCanvas(width, height);
  source.getContext('2d')!.putImageData(new ImageData(rgbaOf(pixels, height, width), width, height), 0, 0);
  const target = new OffscreenCanvas(1920, 1080), context = target.getContext('2d')!;
  context.imageSmoothingEnabled = true; context.imageSmoothingQuality = 'high';
  const rows = Math.round(1080 * width / 1920);
  context.drawImage(source, 0, (height - rows) / 2, width, rows, 0, 0, 1920, 1080);
  const unsharp = srManifest?.unsharp;
  if (unsharp && unsharp.amount > 0) {
    const frame = context.getImageData(0, 0, 1920, 1080);
    sharpenRgba(frame.data, 1920, 1080, unsharp.amount, unsharp.sigma);
    context.putImageData(frame, 0, 0);
  }
  return target.convertToBlob({ type: 'image/png' });
}

self.onmessage = async ({ data }: MessageEvent<{ prompt: string; seed: number; steps: number; size?: 'hd' | 'small' }>) => {
  if (busy) return;
  busy = true;
  try {
    const problem = promptProblem(data.prompt);
    if (problem) throw new Error(problem);
    if (!Number.isInteger(data.seed) || data.seed < 0 || data.seed > 4294967295 || ![16, 32].includes(data.steps)) throw new Error('Choose a whole-number seed between 0 and 4294967295.');
    const hd = data.size === 'hd';
    await load();
    if (hd) await loadUpscalers();
    const prompt = cleanPrompt(data.prompt);
    let blob: Blob, width = 64, height = 64;
    if (hd) {
      const base = await draw(prompt, data.seed, data.steps, 64, 112);
      const sharp = await sharpen(base, 64, 112, data.seed);
      const big = await enlargeTiles(sharp, 256, 448);
      post({ type: 'progress', phase: 'finish', current: 0, total: 1 });
      blob = await to1080(big, 1024, 1792); width = 1920; height = 1080;
    } else {
      const base = await draw(prompt, data.seed, data.steps, 64, 64);
      const canvas = new OffscreenCanvas(64, 64);
      canvas.getContext('2d')!.putImageData(new ImageData(rgbaOf(base, 64, 64), 64, 64), 0, 0);
      blob = await canvas.convertToBlob({ type: 'image/png' });
    }
    post({ type: 'done', blob, prompt, seed: data.seed, steps: data.steps, width, height });
  } catch (error) { post({ type: 'error', message: (error as Error).message || String(error) }); }
  finally { busy = false; }
};
