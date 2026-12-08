import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Icon } from './Brand';
import { ThemeMenu } from './theme';
import { MAX_PROMPT, promptProblem } from './pixelsPrompt.mjs';
import './images.css';

const EXAMPLES = ['A red bus driving down a city street.', 'A snowy mountain beneath a blue sky.', 'A boat floating on a lake.',
  'A person riding a bicycle beside a building.', 'A sunset over the ocean.', 'A green field with trees.'];

export default function Images() {
  const [prompt, setPrompt] = useState(EXAMPLES[0]);
  const [seed, setSeed] = useState('42'), [steps, setSteps] = useState(32), [size, setSize] = useState<'hd' | 'small'>('hd');
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [progress, setProgress] = useState({ phase: '', current: 0, total: 1 });
  const [result, setResult] = useState<{ url: string; prompt: string; seed: number; steps: number; width: number; height: number } | null>(null);
  const worker = useRef<Worker | null>(null), url = useRef('');
  useEffect(() => () => { worker.current?.terminate(); if (url.current) URL.revokeObjectURL(url.current); }, []);
  const stop = () => { worker.current?.terminate(); worker.current = null; setBusy(false); setProgress({ phase: '', current: 0, total: 1 }); };
  const generate = (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    const number = Number(seed), problem = promptProblem(prompt);
    if (problem) { setError(problem); return; }
    if (!seed.trim() || !Number.isInteger(number) || number < 0 || number > 4294967295) { setError('Use a seed from 0 to 4294967295.'); return; }
    setError(''); setBusy(true); setProgress({ phase: 'prepare', current: 0, total: 1 });
    if (!worker.current) {
      worker.current = new Worker(new URL('./pixels.worker.ts', import.meta.url), { type: 'module' });
      worker.current.onmessage = ({ data }) => {
        if (data.type === 'progress') setProgress(data);
        else if (data.type === 'error') { setError(data.message); setBusy(false); setProgress({ phase: '', current: 0, total: 1 }); }
        else if (data.type === 'done') {
          if (url.current) URL.revokeObjectURL(url.current);
          url.current = URL.createObjectURL(data.blob);
          setResult({ url: url.current, prompt: data.prompt, seed: data.seed, steps: data.steps, width: data.width, height: data.height }); setBusy(false);
        }
      };
      worker.current.onerror = () => { setError('The image engine stopped. Try again, or free some browser memory.'); stop(); };
    }
    worker.current.postMessage({ prompt, seed: number, steps, size });
  };
  const percent = Math.round(progress.current / progress.total * 100);
  const label = progress.phase === 'download' ? `Downloading picture model · ${percent}%`
    : progress.phase === 'reader' ? `Downloading prompt reader (Otter 4.13) · ${percent}%`
    : progress.phase === 'upscaler' ? `Downloading 1080p upscalers · ${percent}%`
    : progress.phase === 'generate' ? `Drawing · ${progress.current}/${progress.total} steps`
    : progress.phase === 'sharpen' ? `Sharpening to 448 × 256 · ${progress.current}/${progress.total} steps`
    : progress.phase === 'enlarge' ? `Enlarging to 1792 × 1024 · part ${progress.current + 1}/${progress.total}`
    : progress.phase === 'finish' ? 'Finishing at 1920 × 1080…' : 'Preparing image engine…';
  const file = result ? `kani-pixels-${result.prompt.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'picture'}-${result.seed}.png` : '';
  return <div className="image-studio">
    <header><a href="/" className="image-wordmark">kani<span>.</span></a><nav><a href="/">Chat</a><ThemeMenu /></nav></header>
    <main>
      <div className="image-intro"><span className="image-eyebrow">KANI PIXELS V4 · EXPERIMENTAL</span><h1>Words in.<br />Pixels out.</h1>
        <p>Describe a picture and Kelus’s own diffusion model draws it on your device. Kani Otter 4.13 reads your words.</p></div>
      <div className="image-workspace">
        <section className="image-controls" aria-label="Generation controls">
          <h2>Describe it</h2><p>1920 × 1080 pictures: Pixels v4 draws 112 × 64, then Kelus’s own upscalers sharpen and enlarge it. Streets, landscapes, sky, water and colors work best. Animals, faces, food and text usually come out as smudges.</p>
          <form onSubmit={generate}>
            <label htmlFor="image-prompt">Prompt</label>
            <textarea id="image-prompt" rows={3} maxLength={MAX_PROMPT} required value={prompt} disabled={busy} onChange={e => setPrompt(e.target.value)} />
            <div className="image-examples" aria-label="Example prompts">{EXAMPLES.map(example => <button type="button" key={example} disabled={busy} onClick={() => setPrompt(example)}>{example.replace(/\.$/, '')}</button>)}</div>
            <label htmlFor="image-seed">Seed</label><div className="image-seed"><input id="image-seed" type="number" min="0" max="4294967295" step="1" required value={seed} disabled={busy} onChange={e => setSeed(e.target.value)} />
              <button type="button" disabled={busy} onClick={() => setSeed(String(crypto.getRandomValues(new Uint32Array(1))[0]))}>Randomize</button></div>
            <label htmlFor="image-size">Size</label><select id="image-size" value={size} disabled={busy} onChange={e => setSize(e.target.value === 'small' ? 'small' : 'hd')}><option value="hd">1920 × 1080 · 1080p</option><option value="small">64 × 64 · Quickest</option></select>
            <label htmlFor="image-steps">Diffusion steps</label><select id="image-steps" value={steps} disabled={busy} onChange={e => setSteps(Number(e.target.value))}><option value="16">16 · Quicker</option><option value="32">32 · Standard</option></select>
            <p className="image-fine">Same prompt, seed and steps reproduce the picture on the same device. First use downloads a 173 MiB picture model, 53 MiB of upscalers for 1080p, plus Kani Otter 4.13 (293 MiB) if chat has not already downloaded it. WebGPU required.</p>
            <button type="submit" className="image-generate" disabled={busy}>{busy ? 'Generating…' : 'Generate image'}<Icon name="diagonal" /></button>
            {busy && <button type="button" className="image-cancel" onClick={stop}>Cancel</button>}
          </form>
          <button className="image-clear" disabled={busy} onClick={async () => { stop(); await Promise.all(['kani-pixels-v4', 'kani-pixels-sr-1', 'kani-pixels-v3'].map(name => caches.delete(name).catch(() => false))); setError(''); setProgress({ phase: 'cleared', current: 0, total: 1 }); }}>Free cached picture model storage</button>
          {progress.phase === 'cleared' && <p role="status">Cached picture weights cleared. Chat’s Otter 4.13 copy and your downloaded PNGs are kept.</p>}
        </section>
        <section className="image-output" aria-label="Generated image" aria-busy={busy}>
          <div className="image-canvas">{result ? <img className={result.width > 64 ? 'image-hd' : undefined} src={result.url} alt={`Generated picture: ${result.prompt}`} width={result.width} height={result.height} /> : <div className="image-empty"><span className="image-orbit" /><p>Your next picture starts here.</p><small>Generated pixels. No stock images.</small></div>}</div>
          {busy && <div className="image-progress" role="status"><span>{label}</span>{progress.phase === 'prepare' ? <progress aria-label={label} /> : <progress aria-label={label} value={progress.current} max={progress.total} />}</div>}
          {error && <p className="image-error" role="alert">{error}</p>}
          {result && <div className="image-result"><span>“{result.prompt}” · {result.width} × {result.height} · Seed {result.seed} · {result.steps} steps</span><a href={result.url} download={file}>Download PNG <Icon name="download" /></a></div>}
        </section>
      </div>
      <footer>90.8M parameters plus the first 16 blocks of Kani Otter 4.13 · Kani Pixels v4 · Results are blurry and often wrong; the upscalers sharpen what v4 drew but cannot add missing detail. Sexual, gory and similar prompts are refused.
        Trained on about 25.5M picture views from <a href="https://cocodataset.org/" target="_blank" rel="noreferrer">COCO</a> (captions CC BY 4.0; photos under their Flickr licenses), <a href="https://google.github.io/docci/" target="_blank" rel="noreferrer">DOCCI</a> (CC BY 4.0), <a href="https://huggingface.co/datasets/Spawning/PD12M" target="_blank" rel="noreferrer">PD12M</a> (public-domain pictures; captions CDLA-Permissive-2.0), <a href="https://huggingface.co/datasets/madebyollin/megalith-10m" target="_blank" rel="noreferrer">Megalith-10m</a> (CC0 and public-domain Flickr photos; Florence-2 captions by aipicasso, MIT) and <a href="https://storage.googleapis.com/openimages/web/index.html" target="_blank" rel="noreferrer">Open Images</a> (CC BY 2.0 pictures). Its drawing layers started from Kani Pixels v3. Kani Pixels Upscalers 1 (26.4M + 1.6M parameters, trained from scratch on <a href="https://cocodataset.org/" target="_blank" rel="noreferrer">COCO</a> 2017 photos) take it to 1080p. Aspectus describes pictures; Pixels makes them.</footer>
    </main>
  </div>;
}
