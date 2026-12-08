// Chat's handle on the Kani Pixels v4 worker (the same worker the /images page uses): one picture at a time, 1920 x 1080 by default.
import type { PixelsProgress } from './pixelsLabel';
export { pixelsLabel, type PixelsProgress } from './pixelsLabel';
export interface PixelsPicture { blob: Blob; prompt: string; seed: number; steps: number; width: number; height: number }

let worker: Worker | null = null;


export function drawPicture(prompt: string, onProgress: (progress: PixelsProgress) => void, signal?: AbortSignal, size: 'hd' | 'small' = 'hd'): Promise<PixelsPicture> {
  return new Promise((resolve, reject) => {
    if (!worker) worker = new Worker(new URL('./pixels.worker.ts', import.meta.url), { type: 'module' });
    const current = worker;
    const stop = () => { current.terminate(); if (worker === current) worker = null; reject(new DOMException('Stopped', 'AbortError')); };
    if (signal?.aborted) { stop(); return; }
    signal?.addEventListener('abort', stop, { once: true });
    const done = () => { signal?.removeEventListener('abort', stop); current.onmessage = null; current.onerror = null; };
    current.onmessage = ({ data }) => {
      if (data.type === 'progress') onProgress(data);
      else if (data.type === 'done') { done(); resolve(data); }
      else if (data.type === 'error') { done(); reject(new Error(data.message)); }
    };
    current.onerror = () => { done(); current.terminate(); if (worker === current) worker = null; reject(new Error('The picture engine stopped. Try again, or free some browser memory.')); };
    current.postMessage({ prompt, seed: crypto.getRandomValues(new Uint32Array(1))[0], steps: 32, size });
  });
}
