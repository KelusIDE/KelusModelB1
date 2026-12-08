// Greedy replies from the website's engine (site/b1.js), to compare with `kani-desktop --ask` on the same prompts.
// node desktop/tests/parity.mjs MODEL_ID "prompt" [tokens]
import { readFile } from 'node:fs/promises';
import { Model, enableKernels } from '../../site/b1.js';
const [id, prompt, tokens = '60'] = process.argv.slice(2);
const base = new URL(`../../site/models/${id}/`, import.meta.url);
const manifest = JSON.parse(await readFile(new URL('b1.json', base), 'utf8'));
const bytes = await readFile(new URL('b1.bin', base));
await enableKernels();
const model = new Model(manifest, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
let out = '';
for (const piece of model.generate([{ role: 'user', content: prompt }], { maxTokens: Number(tokens), temperature: 0 })) out += piece;
process.stdout.write(out + '\n');
