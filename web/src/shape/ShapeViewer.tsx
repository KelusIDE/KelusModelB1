// Shows a shape program as a model you can turn with the mouse (Babylon.js), and offers it as .glb (game engines, PBR
// materials) and .stl (3D printing).
import { Component, lazy, Suspense, useEffect, useRef, useState, type ReactNode } from 'react';
import type { ShapeInfo } from './engine.mjs';

// The 3D library is large, so only people who open a model download it.
const ModelViewer = lazy(() => import('./BabylonViewer'));

interface Built { glb: Uint8Array<ArrayBuffer>; info: ShapeInfo; stl: Uint8Array<ArrayBuffer> }
const TIME_LIMIT = 60_000;

// Each viewer gets its own worker, because a program that runs too long is stopped by ending its worker.
function build(worker: Worker, id: number, program: string, detail: number, name: string) {
  return new Promise<Built>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('This model took too long to build.')), TIME_LIMIT);
    worker.onmessage = ({ data }) => {
      if (data.id !== id) return;
      clearTimeout(timer);
      if (data.error) reject(new Error(data.error)); else resolve(data);
    };
    worker.onerror = () => { clearTimeout(timer); reject(new Error('Could not start the 3D builder.')); };
    worker.postMessage({ id, program, detail, name });
  });
}

const NO_3D = "This browser can't show 3D here, but you can still download the file.";

function canDraw3d() {
  try { return !!document.createElement('canvas').getContext('webgl2'); } catch { return false; }
}

class Scene3dGuard extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? <p className="shape-note">{NO_3D}</p> : this.props.children; }
}

function Scene({ mesh }: { mesh: Built }) {
  const [drawable] = useState(canDraw3d);
  if (!drawable) return <p className="shape-note">{NO_3D}</p>;
  return (
    <Scene3dGuard>
      <div className="shape-canvas" role="img" aria-label="3D model. Drag to turn it, scroll to zoom.">
        <Suspense fallback={<div className="shape-canvas shape-empty">Building the model…</div>}>
          <ModelViewer glb={mesh.glb} />
        </Suspense>
      </div>
    </Scene3dGuard>
  );
}

const nameOf = (program: string) => {
  const first = /^#\s*(.+)$/m.exec(program)?.[1]?.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  return first || 'kelus-shape';
};

export function ShapeViewer({ code, live }: { code: string; live: boolean }) {
  const [mesh, setMesh] = useState<Built | null>(null);
  const [error, setError] = useState('');
  const worker = useRef<Worker | null>(null);
  const [complete, setComplete] = useState(false);
  const busy = useRef(false), wanted = useRef<{ source: string; isFinal: boolean } | null>(null), nextId = useRef(1);
  const name = nameOf(code);

  useEffect(() => () => { worker.current?.terminate(); worker.current = null; }, []);

  useEffect(() => {
    // While the model is still writing, build what exists so far with coarser soft parts, skipping ahead if it falls behind.
    const finished = code.lastIndexOf('\n');
    const text = live ? code.slice(0, finished + 1) : code;
    if (!text.trim()) return;
    const start = (source: string, isFinal: boolean) => {
      busy.current = true;
      worker.current ??= new Worker(new URL('./shape.worker.ts', import.meta.url), { type: 'module' });
      build(worker.current, nextId.current++, source, isFinal ? 0.6 : 2, name).then(built => {
        setMesh(built); setError(''); setComplete(isFinal);
      }, (failure: Error) => {
        // Half a program can be invalid for a moment. Only the finished one reports a problem.
        if (isFinal) { setError(`This one didn't build (${failure.message}). Try asking in other words.`); setComplete(false); worker.current?.terminate(); worker.current = null; }
      }).finally(() => {
        busy.current = false;
        const next = wanted.current;
        wanted.current = null;
        if (next) start(next.source, next.isFinal);
      });
    };
    if (busy.current) { wanted.current = { source: text, isFinal: !live }; return; }
    start(text, !live);
  }, [code, live, name]);

  const download = (kind: 'glb' | 'stl') => {
    if (!mesh || !complete) return;
    const url = URL.createObjectURL(new Blob([kind === 'glb' ? mesh.glb : mesh.stl], { type: kind === 'glb' ? 'model/gltf-binary' : 'model/stl' }));
    const link = document.createElement('a');
    link.href = url; link.download = `${name}.${kind}`; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  };

  const info = mesh?.info;
  return (
    <div className="shape-view">
      {mesh ? <Scene mesh={mesh} /> : !error && <div className="shape-canvas shape-empty">Building the model…</div>}
      {error && <p className="shape-note">{error}</p>}
      <div className="preview-foot">
        <span>{live ? <><span className="live-dot" />Building live</> : error ? 'Not built' : !complete ? 'Finishing…' : info ? `${name.replace(/-/g, ' ')} · ${info.size.map(v => Math.round(v * 10) / 10).join(' × ')} mm · ${info.triangles.toLocaleString()} triangles${info.watertight ? ' · watertight' : ''}${info.materials ? ` · ${info.materials} materials` : ''}${info.parts > 1 ? ` · ${info.parts} pieces` : ''}` : 'Not built'}</span>
        <span className="shape-downloads">
          <button type="button" className="copy-button" disabled={!mesh || !complete || live} onClick={() => download('glb')} title="glTF binary with PBR materials, for game engines">Download GLB</button>
          <button type="button" className="copy-button" disabled={!mesh || !complete || live} onClick={() => download('stl')} title="One solid for 3D printing">STL</button>
        </span>
      </div>
    </div>
  );
}
