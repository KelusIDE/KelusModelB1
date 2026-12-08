// Parse JSX/TSX code with esbuild (a transform only: nothing is executed). Used by data/make_react.py and kelus/react_eval.py.
// Reads JSON lines {"id", "code", "loader"} on stdin and writes one JSON line {"id", "ok", "error"} for each.
import { createRequire } from 'node:module';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const esbuild = require(fileURLToPath(new URL('../web/node_modules/esbuild-wasm', import.meta.url)));

for await (const line of createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  const { id, code, loader } = JSON.parse(line);
  try {
    await esbuild.transform(code, { loader, jsx: 'automatic', logLevel: 'silent' });
    process.stdout.write(JSON.stringify({ id, ok: true }) + '\n');
  } catch (error) {
    const first = error.errors?.[0];
    const where = first?.location ? ` (line ${first.location.line})` : '';
    process.stdout.write(JSON.stringify({ id, ok: false, error: first ? first.text + where : String(error.message).slice(0, 300) }) + '\n');
  }
}
esbuild.stop?.();
