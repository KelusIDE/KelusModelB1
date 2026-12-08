// Kani Aspectus: describes a picture in words, on this device. Weights come from kelus/export_aspectus.py
// (b1.json + b1.bin, format 'kelus-aspectus-web'); the network is kelus/aspectus.py's: four stride-2 convolutions -> a 10 x 10 picture
// grid -> transformer encoder -> a caption decoder that looks at the grid, plus a label head ("things" it sees).
// Matrix products use site/b1.js's WebAssembly SIMD kernels when enableKernels() has run, else plain JavaScript.
import { BOS, EOS, PAD, Tokenizer, compiledKernels, enableKernels, loadWeights } from './b1.js';

const erf = x => {  // Abramowitz and Stegun 7.1.26 (error below 1.5e-7)
  const sign = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  return sign * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
};
const gelu = x => 0.5 * x * (1 + erf(x * Math.SQRT1_2));

export class Aspectus {
  constructor(manifest, buffer) {
    if (manifest.format !== 'kelus-aspectus-web' || manifest.version !== 1) throw new Error('Unsupported picture model files');
    this.manifest = manifest;
    this.config = manifest.config;
    this.tokenizer = new Tokenizer(manifest.tokenizer);
    const { width: d, image_size: size } = this.config;
    if (d % 16 || size % 16) throw new Error('Unsupported picture model shape');
    const modules = compiledKernels();
    if (modules) {
      const widest = Math.max(4 * d, 9 * (d / 2), manifest.tokenizer ? this.tokenizer.vocabSize : 0);
      const input = buffer.byteLength + (-buffer.byteLength & 63), output = input + ((8 * widest * 4 + 63) & ~63);
      const end = output + 8 * widest * 4;
      const memory = new WebAssembly.Memory({ initial: Math.ceil(end / 65536) });
      new Uint8Array(memory.buffer).set(new Uint8Array(buffer));
      const run = Object.assign({}, ...modules.map(module => new WebAssembly.Instance(module, { env: { memory } }).exports));
      this.kernel = { run, f32: new Float32Array(memory.buffer), input, output };
      buffer = memory.buffer;
    }
    const data = new Float32Array(buffer, 0, Math.floor(buffer.byteLength / 4));
    this.w = {};
    for (const t of manifest.tensors) {
      const size_ = t.shape.reduce((a, b) => a * b, 1);
      if (t.dtype === 'int8') {
        const scales = t.shape[t.scale_axis === 1 ? 0 : 1];
        if (t.byte_offset + size_ > buffer.byteLength || t.scale + scales > data.length) throw new Error('Picture model weights are incomplete');
        this.w[t.name] = { int8: new Int8Array(buffer, t.byte_offset, size_), scale: data.subarray(t.scale, t.scale + scales), shape: t.shape };
      } else if (!t.name.endsWith('.scale')) {
        if (t.offset + size_ > data.length) throw new Error('Picture model weights are incomplete');
        const view = data.subarray(t.offset, t.offset + size_);
        view.shape = t.shape;
        this.w[t.name] = view;
      }
    }
  }

  get parameterCount() { return this.manifest.parameters; }

  /** x: n rows of `inputs` values -> n rows of `outputs` values (+ bias). Weights are [inputs, outputs]. */
  linear(x, n, name, bias = true) {
    const w = this.w[name + '.weight'], [inputs, outputs] = w.shape, y = new Float32Array(n * outputs), k = this.kernel;
    if (k && w.int8 && outputs % 8 === 0) {
      const base = k.input / 4;
      for (let r = 0; r < n; r += 8) {
        const rows = Math.min(8, n - r);
        if (rows === 1 && outputs % 32 === 0) {
          k.f32.set(x.subarray(r * inputs, (r + 1) * inputs), base);
          k.run.matvec_i8(k.input, w.int8.byteOffset, w.scale.byteOffset, k.output, inputs, outputs);
        } else {
          k.f32.set(x.subarray(r * inputs, (r + rows) * inputs), base);
          if (rows < 8) k.f32.fill(0, base + rows * inputs, base + 8 * inputs);
          k.run.matmul8_i8(k.input, w.int8.byteOffset, w.scale.byteOffset, k.output, inputs, outputs);
        }
        y.set(k.f32.subarray(k.output / 4, k.output / 4 + rows * outputs), r * outputs);
      }
    } else {
      const values = w.int8 || w;
      for (let r = 0; r < n; r++) {
        const out = y.subarray(r * outputs, (r + 1) * outputs);
        for (let i = 0; i < inputs; i++) {
          const v = x[r * inputs + i], row = i * outputs;
          if (v) for (let j = 0; j < outputs; j++) out[j] += v * values[row + j];
        }
        if (w.int8) for (let j = 0; j < outputs; j++) out[j] *= w.scale[j];
      }
    }
    if (bias) {
      const b = this.w[name + '.bias'];
      for (let r = 0; r < n; r++) for (let j = 0; j < outputs; j++) y[r * outputs + j] += b[j];
    }
    return y;
  }

  norm(x, n, name) {
    const gain = this.w[name + '.weight'], bias = this.w[name + '.bias'], d = gain.length, y = new Float32Array(n * d);
    for (let r = 0; r < n; r++) {
      let mean = 0, variance = 0;
      for (let i = 0; i < d; i++) mean += x[r * d + i];
      mean /= d;
      for (let i = 0; i < d; i++) variance += (x[r * d + i] - mean) ** 2;
      const scale = 1 / Math.sqrt(variance / d + 1e-5);
      for (let i = 0; i < d; i++) y[r * d + i] = (x[r * d + i] - mean) * scale * gain[i] + bias[i];
    }
    return y;
  }

  /** Scaled dot-product attention of q [t, d] over k, v [s, d] (rows `stride` apart), head by head. */
  attend(q, t, k, v, s, stride = this.config.width, causal = false) {
    const d = this.config.width, heads = this.config.heads, h = d / heads, scale = 1 / Math.sqrt(h);
    const out = new Float32Array(t * d), scores = new Float32Array(s);
    for (let head = 0; head < heads; head++) {
      const o = head * h;
      for (let i = 0; i < t; i++) {
        const last = causal ? i + 1 : s;
        let top = -Infinity;
        for (let j = 0; j < last; j++) {
          let dot = 0;
          for (let c = 0; c < h; c++) dot += q[i * d + o + c] * k[j * stride + o + c];
          scores[j] = dot * scale;
          if (scores[j] > top) top = scores[j];
        }
        let total = 0;
        for (let j = 0; j < last; j++) total += scores[j] = Math.exp(scores[j] - top);
        for (let j = 0; j < last; j++) {
          const p = scores[j] / total;
          for (let c = 0; c < h; c++) out[i * d + o + c] += p * v[j * stride + o + c];
        }
      }
    }
    return out;
  }

  /** RGB bytes [size * size * 3] (rows top to bottom) -> picture grid [cells, width]. */
  encode(pixels) {
    const { image_size: size, width: d, encoder_layers: layers } = this.config;
    if (pixels.length !== size * size * 3) throw new Error(`The picture must be ${size} x ${size} RGB`);
    let x = Float32Array.from(pixels, p => p / 127.5 - 1), side = size, channels = 3;
    for (let i = 0; i < 4; i++) {  // 3 x 3 convolution, stride 2, padding 1, as patches times a matrix
      const half = side / 2, patches = new Float32Array(half * half * 9 * channels);
      for (let oy = 0; oy < half; oy++) for (let ox = 0; ox < half; ox++) {
        const base = (oy * half + ox) * 9 * channels;
        for (let dy = 0; dy < 3; dy++) for (let dx = 0; dx < 3; dx++) {
          const iy = 2 * oy + dy - 1, ix = 2 * ox + dx - 1, at = base + (dy * 3 + dx) * channels;
          if (iy >= 0 && iy < side && ix >= 0 && ix < side) patches.set(x.subarray((iy * side + ix) * channels, (iy * side + ix + 1) * channels), at);
        }
      }
      x = this.linear(patches, half * half, `convolutions.${i}`);
      side = half;
      channels = this.w[`convolutions.${i}.bias`].length;
      if (i < 3) {
        x = this.norm(x, side * side, `convolution_norms.${i}`);
        for (let j = 0; j < x.length; j++) x[j] = gelu(x[j]);
      }
    }
    const cells = side * side, position = this.w.picture_position;
    for (let j = 0; j < cells * d; j++) x[j] += position[j];
    for (let l = 0; l < layers; l++) {
      const p = `encoder.${l}.`, y = this.norm(x, cells, p + 'norm1');
      const q = this.linear(y, cells, p + 'attention.query'), kv = this.linear(y, cells, p + 'attention.key_value');
      const o = this.linear(this.attend(q, cells, kv, kv.subarray(d), cells, 2 * d), cells, p + 'attention.out');
      for (let j = 0; j < x.length; j++) x[j] += o[j];
      const up = this.linear(this.norm(x, cells, p + 'norm2'), cells, p + 'feed_forward.up');
      for (let j = 0; j < up.length; j++) up[j] = gelu(up[j]);
      const down = this.linear(up, cells, p + 'feed_forward.down');
      for (let j = 0; j < x.length; j++) x[j] += down[j];
    }
    return { cells, grid: this.norm(x, cells, 'encoder_norm') };
  }

  /** Probability of each label, from the mean of the picture grid. */
  labels(picture) {
    const d = this.config.width, mean = new Float32Array(d);
    for (let c = 0; c < picture.cells; c++) for (let i = 0; i < d; i++) mean[i] += picture.grid[c * d + i] / picture.cells;
    const y = this.norm(mean, 1, 'label_norm'), w = this.w['label_head.weight'], b = this.w['label_head.bias'], count = b.length;
    return Array.from({ length: count }, (_, k) => {
      let z = b[k];
      for (let i = 0; i < d; i++) z += w[k * d + i] * y[i];
      return 1 / (1 + Math.exp(-z));
    });
  }

  scores(x) {
    const table = this.w['token.weight'], d = this.config.width, vocab = table.shape[0], k = this.kernel;
    if (k && table.int8) {
      k.f32.set(x, k.input / 4);
      k.run.rows_dot_i8(k.input, table.int8.byteOffset, table.scale.byteOffset, k.output, vocab, d);
      return k.f32.slice(k.output / 4, k.output / 4 + vocab);
    }
    const values = table.int8 || table, out = new Float32Array(vocab);
    for (let r = 0; r < vocab; r++) {
      let s = 0;
      for (let i = 0; i < d; i++) s += x[i] * values[r * d + i];
      out[r] = table.int8 ? s * table.scale[r] : s;
    }
    return out;
  }

  embed(token, position, style) {
    const table = this.w['token.weight'], d = this.config.width, x = new Float32Array(d), pos = this.w.token_position;
    for (let i = 0; i < d; i++) x[i] = (table.int8 ? table.int8[token * d + i] * table.scale[token] : table[token * d + i]) + pos[position * d + i];
    if (style !== undefined && this.w['style.weight']) for (let i = 0; i < d; i++) x[i] += this.w['style.weight'][style * d + i];
    return x;
  }

  /**
   * Description with no repeated 4-gram. style: a name from config.styles ('caption', 'detailed', ...).
   * beam 1 is greedy; beam k (at most 8) keeps the k likeliest partial descriptions and returns the finished one with the
   * best summed log probability / length**alpha (beam 5 scored COCO CIDEr-D 71.1 vs greedy 66.2 with Aspectus 1's Kaggle model).
   * The k rows go through each weight matrix together, so a step costs far less than k greedy steps.
   */
  describe(pixels, { style = 'caption', maxTokens = 110, picture = this.encode(pixels), beam = 1, alpha = 1, prefix = [BOS] } = {}) {
    const { width: d, decoder_layers: layers, max_tokens: longest, styles = [] } = this.config;
    const styleId = styles.length ? Math.max(0, styles.indexOf(style)) : undefined;
    const width = Math.max(1, Math.min(8, Math.floor(beam) || 1)), limit = Math.min(maxTokens + prefix.length - 1, longest);
    if (!prefix.length || prefix[0] !== BOS || prefix.length > longest) throw new Error('The image question exceeds this model’s context.');
    const look = Array.from({ length: layers }, (_, l) => this.linear(picture.grid, picture.cells, `decoder.${l}.look.key_value`));
    const cache = () => Array.from({ length: layers }, () => Array.from({ length: width }, () => new Float32Array((longest + 1) * d)));
    let keys = cache(), values = cache(), spareKeys = width > 1 ? cache() : null, spareValues = width > 1 ? cache() : null;
    let rows = [{ tokens: [...prefix], score: 0 }];
    const finished = [];
    const normalized = row => row.score / Math.max(1, row.tokens.length - prefix.length) ** alpha;
    for (let t = 0; t < limit; t++) {
      const n = rows.length, x = new Float32Array(n * d);
      rows.forEach((row, b) => x.set(this.embed(row.tokens[t], t, t === 0 ? styleId : undefined), b * d));
      for (let l = 0; l < layers; l++) {
        const p = `decoder.${l}.`, y = this.norm(x, n, p + 'norm1');
        const q = this.linear(y, n, p + 'attention.query'), kv = this.linear(y, n, p + 'attention.key_value');
        const mixed = new Float32Array(n * d);
        for (let b = 0; b < n; b++) {
          keys[l][b].set(kv.subarray(2 * b * d, (2 * b + 1) * d), t * d);
          values[l][b].set(kv.subarray((2 * b + 1) * d, (2 * b + 2) * d), t * d);
          mixed.set(this.attend(q.subarray(b * d, (b + 1) * d), 1, keys[l][b], values[l][b], t + 1), b * d);
        }
        let o = this.linear(mixed, n, p + 'attention.out');
        for (let i = 0; i < n * d; i++) x[i] += o[i];
        const q2 = this.linear(this.norm(x, n, p + 'norm2'), n, p + 'look.query');
        o = this.linear(this.attend(q2, n, look[l], look[l].subarray(d), picture.cells, 2 * d), n, p + 'look.out');
        for (let i = 0; i < n * d; i++) x[i] += o[i];
        const up = this.linear(this.norm(x, n, p + 'norm3'), n, p + 'feed_forward.up');
        for (let i = 0; i < up.length; i++) up[i] = gelu(up[i]);
        const down = this.linear(up, n, p + 'feed_forward.down');
        for (let i = 0; i < n * d; i++) x[i] += down[i];
      }
      if (t < prefix.length - 1) continue;
      const h = this.norm(x, n, 'decoder_norm'), candidates = [];
      for (let b = 0; b < n; b++) {
        const tokens = rows[b].tokens, logits = this.scores(h.subarray(b * d, (b + 1) * d));
        logits[PAD] = logits[BOS] = -Infinity;
        if (prefix.length > 1) logits[259] = logits[260] = -Infinity;
        if (tokens.length - prefix.length >= 4) {  // never repeat an answer 4-gram
          const a = tokens.at(-3), b2 = tokens.at(-2), c = tokens.at(-1);
          for (let j = prefix.length; j + 3 < tokens.length; j++) if (tokens[j] === a && tokens[j + 1] === b2 && tokens[j + 2] === c) logits[tokens[j + 3]] = -Infinity;
        }
        if (width === 1) {
          let pick = 0;
          for (let j = 1; j < logits.length; j++) if (logits[j] > logits[pick]) pick = j;
          candidates.push({ b, token: pick, score: 0 });
          continue;
        }
        let top = -Infinity, total = 0;
        for (let j = 0; j < logits.length; j++) if (logits[j] > top) top = logits[j];
        for (let j = 0; j < logits.length; j++) total += Math.exp(logits[j] - top);
        const shift = rows[b].score - top - Math.log(total), best = [];  // the width + 1 likeliest next tokens
        for (let j = 0; j < logits.length; j++) {
          if (logits[j] === -Infinity || (best.length > width && logits[j] <= best[width].value)) continue;
          best.push({ token: j, value: logits[j] });
          best.sort((m, k) => k.value - m.value);
          if (best.length > width + 1) best.pop();
        }
        for (const { token, value } of best) candidates.push({ b, token, score: value + shift });
      }
      if (width === 1) {
        const { token } = candidates[0];
        if (token === EOS) { finished.push({ tokens: rows[0].tokens, score: 0 }); break; }
        rows[0].tokens.push(token);
        continue;
      }
      candidates.sort((m, k) => k.score - m.score);
      const next = [];
      for (const c of candidates.slice(0, 2 * width)) {
        if (c.token === EOS) finished.push({ tokens: rows[c.b].tokens, score: c.score / Math.max(1, rows[c.b].tokens.length - prefix.length) ** alpha });
        else if (next.length < width) next.push({ parent: c.b, tokens: [...rows[c.b].tokens, c.token], score: c.score });
      }
      if (!next.length) break;
      for (let l = 0; l < layers; l++) next.forEach((row, i) => {  // each kept row takes its parent's cache
        spareKeys[l][i].set(keys[l][row.parent].subarray(0, (t + 1) * d));
        spareValues[l][i].set(values[l][row.parent].subarray(0, (t + 1) * d));
      });
      [keys, spareKeys, values, spareValues] = [spareKeys, keys, spareValues, values];
      rows = next;
      if (finished.length >= width && Math.max(...finished.map(f => f.score)) >= Math.max(...rows.map(normalized))) break;
    }
    const pool = finished.length ? finished : rows.map(row => ({ tokens: row.tokens, score: normalized(row) }));
    const tokens = pool.reduce((m, k) => (k.score > m.score ? k : m)).tokens;
    const pieces = tokens.slice(prefix.length).map(token => this.tokenizer.tokenBytes(token)), bytes = new Uint8Array(pieces.reduce((n, b) => n + b.length, 0));
    pieces.reduce((at, b) => (bytes.set(b, at), at + b.length), 0);
    return new TextDecoder('utf-8').decode(bytes);
  }

  answer(pixels, question, options = {}) {
    if (this.config.question_format !== 'question-answer-v1') throw new Error('This Aspectus checkpoint was trained for captions, not image questions.');
    if (typeof question !== 'string' || !question.trim()) throw new Error('Ask a question about the image.');
    const prefix = [BOS, ...this.tokenizer.encode(`Question: ${question.trim()}\nAnswer:`)];
    if (prefix.length >= this.config.max_tokens) throw new Error('The image question exceeds this model’s context.');
    return this.describe(pixels, { ...options, style: 'caption', prefix }).trim();
  }

  /** Description plus the labels above `threshold` (at most `top`). */
  look(pixels, { style = 'caption', maxTokens = 110, top = 5, threshold = 0.3, beam = 1 } = {}) {
    const picture = this.encode(pixels);
    const probability = this.labels(picture);
    const things = probability.map((p, i) => [this.manifest.labels[i], p]).filter(([, p]) => p >= threshold)
      .sort((a, b) => b[1] - a[1]).slice(0, top).map(([name, p]) => ({ name, probability: Math.round(p * 1000) / 1000 }));
    return { description: this.describe(pixels, { style, maxTokens, picture, beam }), things };
  }
}

export async function loadAspectus(base = 'models/aspectus/', fetcher = fetch) {
  const response = await fetcher(base + 'b1.json');
  if (!response.ok) throw new Error('Could not load the picture model description.');
  const manifest = await response.json();
  const weights = await loadWeights(base, manifest, fetcher, { chunkBytes: 4 * 1024 * 1024 });
  await enableKernels();
  return new Aspectus(manifest, weights);
}
