// Cide on a public coder (Qwen2.5-Coder, fine-tuned by Kelus Corp.), run on this device by transformers.js: ONNX Runtime
// on WebGPU with 4-bit weights and FP16 support. Loaded only when such a model is picked, behind the same
// Model interface as Kani's own models (engine.ts), so the chat code does not change.
//
// A model folder (e.g. models/cide-6/) holds b1.json (name, system prompt, context, weights_sha256: the same manifest
// name as Kani's models, so the update check works), the Hugging Face config and tokenizer files, and
// onnx/model_q4f16.onnx. ONNX Runtime's own files are served from this site: the CSP allows no script CDN.
import type { Model, Turn } from './engine';
import ortMjs from '../node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs?url';
// The matching wasm is 25.6 MiB, over Cloudflare Pages' 25 MiB file limit, so it is not bundled: it is published with
// the models (GitHub Releases through the kani-models Worker; site/_redirects sends this path there).
// Its version must match the onnxruntime-web that @huggingface/transformers depends on.
const ORT_WASM = 'models/onnxruntime-web-1.31.0-dev.20260914/ort-wasm-simd-threaded.asyncify.wasm';

export interface QwenManifest {
  name: string; codename: string; kind: 'qwen'; system: string; dtype: string;
  training: { steps?: number }; config: { context: number }; weights_sha256: string; base_model?: string;
}

export interface QwenModel extends Model { name: string; lost: Promise<unknown>; destroy(): void; manifest: QwenManifest }

// Text pieces from the streamer, handed to an async iterator as they come.
function channel<T>() {
  const items: T[] = [];
  let wake: (() => void) | null = null, closed = false, failure: unknown = null;
  return {
    push(item: T) { items.push(item); wake?.(); },
    close(error?: unknown) { closed = true; failure = error ?? null; wake?.(); },
    async *read() {
      for (;;) {
        if (items.length) { yield items.shift()!; continue; }
        if (failure) throw failure;
        if (closed) return;
        await new Promise<void>(resolve => { wake = resolve; });
        wake = null;
      }
    },
  };
}

export async function loadQwenModel(base: string, onProgress?: (fraction: number) => void): Promise<QwenModel> {
  const folder = new URL(base, location.href);
  const manifest: QwenManifest = await (await fetch(new URL('b1.json', folder), { cache: 'no-cache' })).json();
  if (manifest.kind !== 'qwen') throw new Error(`${base} is not a Qwen model folder`);
  const adapter = 'gpu' in navigator ? await (navigator as Navigator & { gpu: { requestAdapter(): Promise<{ features: { has(name: string): boolean } } | null> } }).gpu.requestAdapter().catch(() => null) : null;
  if (!adapter?.features.has('shader-f16')) throw new Error('Cide Qwen needs WebGPU with FP16 support. Use a supported browser or select another Kani model.');
  const { AutoTokenizer, AutoModelForCausalLM, TextStreamer, InterruptableStoppingCriteria, StoppingCriteriaList, env } =
    await import('@huggingface/transformers');
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = new URL('..', folder).pathname;  // a path: transformers.js joins it with "/" and would break "https://"
  env.useWasmCache = false;  // else ONNX Runtime's loader becomes a blob: script, which the CSP blocks
  const onnx = env.backends.onnx as { wasm?: { wasmPaths?: unknown } };
  if (onnx.wasm) onnx.wasm.wasmPaths = { mjs: new URL(ortMjs, location.href).href, wasm: new URL(ORT_WASM, location.href).href };
  const id = folder.pathname.replace(/\/$/, '').split('/').pop()!;
  const files = new Map<string, number>();
  const progress = (event: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (event.status !== 'progress' || !event.file || !event.total) return;
    files.set(event.file, (event.loaded ?? 0) / event.total);
    onProgress?.([...files.values()].reduce((a, b) => a + b, 0) / Math.max(files.size, 1));
  };
  const tokenizer = await AutoTokenizer.from_pretrained(id);
  const model = await AutoModelForCausalLM.from_pretrained(id, {
    device: 'webgpu', dtype: manifest.dtype as 'q4f16', use_external_data_format: true, progress_callback: progress,
  });
  const context = manifest.config.context;
  const chat = (messages: Turn[]) => [{ role: 'system', content: manifest.system }, ...messages];
  const count = (messages: Turn[]) => tokenizer.encode(
    tokenizer.apply_chat_template(chat(messages), { add_generation_prompt: true, tokenize: false }) as string, { add_special_tokens: false }).length;
  let destroyed = false, stopLost: () => void = () => {};
  const lost = new Promise<void>(resolve => { stopLost = resolve; });

  return {
    name: 'WebGPU', manifest, lost,
    config: { context },
    parameterCount: 1_543_714_304,
    tokenizer: { encode: (text: string) => tokenizer.encode(text, { add_special_tokens: false }) },
    // Drop the oldest turns (two at a time) until the prompt and the reply fit the context.
    preparePrompt(messages: Turn[], reserve = 64) {
      let omitted = 0;
      while (messages.length - omitted > 1 && count(messages.slice(omitted)) + reserve > context) omitted += 2;
      return { omitted };
    },
    async *generate(messages: Turn[], { maxTokens, temperature }: { maxTokens: number; temperature: number }) {
      if (destroyed) throw new Error('This model was closed.');
      const out = channel<string>(), stop = new InterruptableStoppingCriteria();
      const criteria = new StoppingCriteriaList();
      criteria.push(stop);
      const inputs = tokenizer.apply_chat_template(chat(messages), { add_generation_prompt: true, return_dict: true }) as Record<string, unknown>;
      const streamer = new TextStreamer(tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: (text: string) => { if (text) out.push(text); } });
      const running = model.generate({
        ...inputs, max_new_tokens: maxTokens, do_sample: temperature > 0, temperature: temperature || 1, top_k: 30,
        repetition_penalty: 1.05, streamer, stopping_criteria: criteria,
      }).then(() => out.close(), (error: unknown) => out.close(error));
      try {
        yield* out.read();
      } finally {
        stop.interrupt();  // the reader stopped early (Stop pressed): end the generation too
        await running;
      }
    },
    destroy() { destroyed = true; stopLost(); void model.dispose(); },
  } as QwenModel;
}
