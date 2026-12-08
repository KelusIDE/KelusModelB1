import { Aspectus } from '../../site/aspectus.js';
import { enableKernels, loadWeights } from '../../site/b1.js';
import questions from '../../site/models/aspectus-vqa-1/b1.json' with { type: 'json' };
import captions from '../../site/models/aspectus-2/b1.json' with { type: 'json' };
import { runPicture } from './picture-job.mjs';

const models = { 'models/aspectus-vqa-1/': ['aspectus-vqa-1', questions], 'models/aspectus-2/': ['aspectus-2', captions] } as const;
const load = async (base: keyof typeof models, progress: (value: number) => void) => {
  const [id, manifest] = models[base];
  const url = `https://kani-models.chatgpt-ai-5-2o2.workers.dev/v1/${id}/${manifest.weights_sha256}/`;
  const ranges = new Set<string>();
  let downloaded = 0;
  const fetcher: typeof fetch = async (input, init) => {
    const response = await fetch(input, init);
    const range = new Headers(init?.headers).get('Range') || '';
    if (response.status !== 206 || !range || ranges.has(range)) return response;
    const bytes = await response.arrayBuffer();
    ranges.add(range); downloaded += bytes.byteLength;
    progress(Math.min(99, downloaded / manifest.bytes * 100));
    return new Response(bytes, { status: response.status, headers: response.headers });
  };
  const buffer = await loadWeights(url, manifest, fetcher, { chunkBytes: 4 * 1024 * 1024 });
  await enableKernels();
  return new Aspectus(manifest, buffer);
};
self.onmessage = ({ data }: MessageEvent<{ id: string; file: Blob; question: string }>) => {
  void runPicture(data, { load, send: (event: unknown) => self.postMessage(event) });
};
