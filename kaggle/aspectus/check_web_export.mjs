import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { Aspectus } from '../../site/aspectus.js';
import { enableKernels } from '../../site/b1.js';

const root = process.argv[2];
if (!root) throw Error('Usage: node kaggle/aspectus/check_web_export.mjs EXPORT_DIRECTORY');
const manifest = JSON.parse(await readFile(join(root, 'b1.json'), 'utf8'));
const bytes = await readFile(join(root, 'b1.bin'));
assert.equal(bytes.length, manifest.bytes);
assert.equal(createHash('sha256').update(bytes).digest('hex'), manifest.weights_sha256);
assert.equal(manifest.config.question_format, 'question-answer-v1');
assert.ok(await enableKernels());
const model = new Aspectus(manifest, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const samples = JSON.parse(await readFile(join(root, 'samples.json'), 'utf8'));
const results = [];
for (const sample of samples) {
  const pixels = await readFile(join(root, sample.pixels));
  const started = performance.now();
  const prediction = model.answer(pixels, sample.question, { maxTokens: 48 });
  const result = { ...sample, quantized_prediction: prediction, seconds: (performance.now() - started) / 1000 };
  console.log(JSON.stringify(result));
  assert.equal(prediction, sample.prediction, 'int8 browser output differs from inspected float32 output');
  results.push(result);
}
await writeFile(join(root, 'web-check.json'), JSON.stringify({ weights_sha256: manifest.weights_sha256, samples: results }, null, 2));
