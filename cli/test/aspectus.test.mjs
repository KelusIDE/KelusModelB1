import test from 'node:test';
import assert from 'node:assert/strict';
import { Aspectus } from '../../site/aspectus.js';
import { disableKernels, enableKernels } from '../../site/b1.js';

// A tiny random Kani Aspectus in the layout kelus/export_aspectus.py writes (float32 or int8), built here so the test
// needs no model download. The real export was checked against kelus/aspectus.py (MLX) by hand: float32 matches exactly.
function tinyModel({ int8 = false, seed = 7, maxTokens = 12 } = {}) {
  let state = seed;
  const random = () => ((state = (state * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5) * 0.4;
  const d = 32, size = 32, vocab = 256 + 5 + 7, classes = 8, layers = { encoder: 1, decoder: 1 };
  const config = { image_size: size, width: d, heads: 4, encoder_layers: 1, decoder_layers: 1, max_tokens: maxTokens, styles: ['narrative', 'caption'] };
  const tensors = [], floats = [], bytes = [];
  let offset = 0;
  const add = (name, shape, fill = random, layout) => {
    const n = shape.reduce((a, b) => a * b, 1), values = Float32Array.from({ length: n }, fill);
    if (int8 && layout) {
      const axis = layout === 'rows' ? 1 : 0, [rows, cols] = shape, scales = new Float32Array(axis ? rows : cols), q = new Int8Array(n);
      for (let k = 0; k < scales.length; k++) {
        let top = 0;
        for (let i = 0; i < (axis ? cols : rows); i++) top = Math.max(top, Math.abs(values[axis ? k * cols + i : i * cols + k]));
        scales[k] = top / 127 || 1;
      }
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) q[r * cols + c] = Math.round(values[r * cols + c] / scales[axis ? r : c]);
      tensors.push({ name: name + '.scale', shape: [scales.length], offset });
      floats.push(scales); offset += scales.length;
      bytes.push({ name, shape, q, axis, scale: offset - scales.length, layout });
      return;
    }
    tensors.push({ name, shape, offset, ...(layout ? { layout } : {}) });
    floats.push(values); offset += n;
  };
  const one = () => 1, zero = () => 0;
  const channels = [3, d / 8, d / 4, d / 2, d];
  for (let i = 0; i < 4; i++) {
    add(`convolutions.${i}.weight`, [9 * channels[i], channels[i + 1]], random, 'patches');
    add(`convolutions.${i}.bias`, [channels[i + 1]], zero);
    if (i < 3) { add(`convolution_norms.${i}.weight`, [channels[i + 1]], one); add(`convolution_norms.${i}.bias`, [channels[i + 1]], zero); }
  }
  add('picture_position', [(size / 16) ** 2, d]);
  for (const [kind, count] of Object.entries(layers)) for (let l = 0; l < count; l++) {
    const p = `${kind}.${l}.`;
    for (const n of kind === 'decoder' ? ['norm1', 'norm2', 'norm3'] : ['norm1', 'norm2']) { add(p + n + '.weight', [d], one); add(p + n + '.bias', [d], zero); }
    for (const a of kind === 'decoder' ? ['attention', 'look'] : ['attention']) {
      add(p + a + '.query.weight', [d, d], random, 'inputs_outputs'); add(p + a + '.query.bias', [d], zero);
      add(p + a + '.key_value.weight', [d, 2 * d], random, 'inputs_outputs'); add(p + a + '.key_value.bias', [2 * d], zero);
      add(p + a + '.out.weight', [d, d], random, 'inputs_outputs'); add(p + a + '.out.bias', [d], zero);
    }
    add(p + 'feed_forward.up.weight', [d, 4 * d], random, 'inputs_outputs'); add(p + 'feed_forward.up.bias', [4 * d], zero);
    add(p + 'feed_forward.down.weight', [4 * d, d], random, 'inputs_outputs'); add(p + 'feed_forward.down.bias', [d], zero);
  }
  for (const n of ['encoder_norm', 'label_norm', 'decoder_norm']) { add(n + '.weight', [d], one); add(n + '.bias', [d], zero); }
  add('label_head.weight', [classes, d]); add('label_head.bias', [classes], zero);
  add('token.weight', [vocab, d], random, 'rows');
  add('token_position', [config.max_tokens + 1, d]);
  add('style.weight', [2, d]);
  let position = offset * 4;
  const placed = bytes.map(b => { const at = position; position += b.q.length; return { ...b, at }; });
  const buffer = new ArrayBuffer(position + (-position & 3)), f32 = new Float32Array(buffer, 0, offset);
  let at = 0;
  for (const f of floats) { f32.set(f, at); at += f.length; }
  for (const b of placed) {
    new Int8Array(buffer, b.at, b.q.length).set(b.q);
    tensors.push({ name: b.name, shape: b.shape, dtype: 'int8', byte_offset: b.at, scale: b.scale, scale_axis: b.axis, layout: b.layout });
  }
  const manifest = { format: 'kelus-aspectus-web', version: 1, name: 'tiny', config, tokenizer: { kind: 'bpe', merges: [[104, 105], [32, 116], [116, 104], [101, 32], [97, 110], [115, 32], [261, 32]] },
    labels: Array.from({ length: classes }, (_, i) => `thing ${i}`), tensors, parameters: offset };
  return new Aspectus(manifest, buffer);
}

const pixels = Uint8Array.from({ length: 32 * 32 * 3 }, (_, i) => (i * 37) % 256);

test('caption checkpoints cannot claim to answer image questions', () => {
  assert.throws(() => tinyModel().answer(pixels, 'How many?'), /trained for captions/);
});

test('image answers prefill the question and return only generated answer tokens', () => {
  const model = tinyModel({ maxTokens: 128 });
  model.config.question_format = 'question-answer-v1';
  const inputs = [], states = [];
  const embed = model.embed.bind(model);
  model.embed = (token, position, style) => { inputs.push(token); return embed(token, position, style); };
  model.scores = hidden => {
    states.push([...hidden]);
    const logits = new Float32Array(model.tokenizer.vocabSize).fill(-100);
    logits[states.length % 2 ? 65 : 258] = 10;
    return logits;
  };
  assert.equal(model.answer(pixels, 'Count shapes.', { maxTokens: 3 }), 'A');
  const expected = [257, ...model.tokenizer.encode('Question: Count shapes.\nAnswer:')];
  assert.deepEqual(inputs.slice(0, expected.length), expected);
  const first = states[0]; states.length = 0;
  model.answer(pixels, 'Read text.', { maxTokens: 3 });
  assert.ok(first.some((v, i) => Math.abs(v - states[0][i]) > 1e-5), 'question changes decoder state');
  assert.throws(() => model.answer(pixels, ''), /Ask a question/);
  assert.throws(() => model.answer(pixels, 'word '.repeat(100)), /exceeds/);
});

test('plain JavaScript and the WebAssembly int8 kernels see the same picture', async () => {
  disableKernels();
  const plain = tinyModel({ int8: true }).encode(pixels);
  assert.ok(await enableKernels(), 'WebAssembly SIMD kernels compile in Node');
  const fast = tinyModel({ int8: true }).encode(pixels);
  disableKernels();
  assert.equal(plain.cells, 4);
  let worst = 0;
  for (let i = 0; i < plain.grid.length; i++) worst = Math.max(worst, Math.abs(plain.grid[i] - fast.grid[i]));
  assert.ok(worst < 1e-3, `largest difference ${worst}`);
});

test('int8 weights stay close to float32 ones', () => {
  const exact = tinyModel().encode(pixels), small = tinyModel({ int8: true }).encode(pixels);
  let dot = 0, a = 0, b = 0;
  for (let i = 0; i < exact.grid.length; i++) { dot += exact.grid[i] * small.grid[i]; a += exact.grid[i] ** 2; b += small.grid[i] ** 2; }
  assert.ok(dot / Math.sqrt(a * b) > 0.99, 'picture grids point the same way');
});

test('a description stops at the token limit and labels are probabilities', () => {
  const model = tinyModel();
  const seen = model.look(pixels, { maxTokens: 6, threshold: 0 });
  assert.equal(typeof seen.description, 'string');
  assert.ok(seen.things.length <= 5 && seen.things.every(t => t.probability >= 0 && t.probability <= 1 && t.name.startsWith('thing')));
  assert.equal(model.describe(pixels, { maxTokens: 6 }), model.describe(pixels, { maxTokens: 6 }), 'greedy is repeatable');
});

test('beam search keeps its best description and runs the same with or without the kernels', async () => {
  const model = tinyModel({ int8: true });
  const wide = model.describe(pixels, { maxTokens: 8, beam: 4 });
  assert.equal(typeof wide, 'string');
  assert.equal(model.describe(pixels, { maxTokens: 8, beam: 1 }), model.describe(pixels, { maxTokens: 8 }), 'beam 1 is greedy');
  assert.ok(await enableKernels());
  const fast = tinyModel({ int8: true }).describe(pixels, { maxTokens: 8, beam: 4 });
  disableKernels();
  assert.equal(fast, wide, 'eight-row kernels and plain JavaScript agree');
  assert.equal(model.look(pixels, { maxTokens: 8, beam: 4, threshold: 0 }).description, wide);
});

test('wrong files and wrong picture sizes are refused', () => {
  assert.throws(() => new Aspectus({ format: 'kelus-b1-web', version: 1 }, new ArrayBuffer(8)), /Unsupported picture model/);
  assert.throws(() => tinyModel().encode(new Uint8Array(10)), /32 x 32 RGB/);
});
