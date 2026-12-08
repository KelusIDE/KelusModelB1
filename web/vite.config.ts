import { rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defaultClientConditions, defineConfig, type Plugin } from 'vite';

const site = fileURLToPath(new URL('../site', import.meta.url));




const clearAssets = (): Plugin => ({
  name: 'clear-old-assets',
  apply: 'build',
  buildStart() { rmSync(`${site}/assets`, { recursive: true, force: true }); },
});

export default defineConfig(({ command }) => ({
  plugins: [react(), tailwindcss(), clearAssets()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
    // ONNX Runtime without its 25.6 MiB WebGPU wasm bundled in (over Cloudflare Pages' 25 MiB file limit): the code
    // that uses it sets wasmPaths itself (src/qwenModel.ts loads it from the model host, src/voice.worker.ts bundles its own).
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },

  publicDir: command === 'serve' ? site : false,
  server: { fs: { allow: ['..'] } },
  build: { outDir: site, emptyOutDir: false, assetsDir: 'assets', target: 'es2022' },
}));
