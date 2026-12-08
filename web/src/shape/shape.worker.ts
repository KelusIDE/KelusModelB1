// Turns shape programs into meshes away from the page, so a slow one cannot freeze the chat. See engine.mjs for the language.
import Module from 'manifold-3d';
import wasmUrl from 'manifold-3d/manifold.wasm?url';
import { createEngine, toGlb, toStl } from './engine.mjs';

type Engine = Awaited<ReturnType<typeof createEngine>>;
let engine: Promise<Engine> | null = null;
const post = (message: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(message, transfer);

self.onmessage = async ({ data }: MessageEvent<{ id: number; program: string; detail: number; name: string }>) => {
  const { id, program, detail, name } = data;
  try {
    engine ??= createEngine(() => Module({ locateFile: () => wasmUrl }));
    const mesh = (await engine).run(program, { detail });
    const stl = toStl(mesh, name);
    const glb = toGlb(mesh, { name });  // painted parts with PBR materials; a plain program gets one grey material
    post({ id, glb, info: mesh.info, stl }, [glb.buffer, stl.buffer]);
  } catch (error) {
    post({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
