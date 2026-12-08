import { Model } from '../../site/b1.js';

// Kani Otter's residual stream after its first `layers` blocks, one row per token (no final norm): the caption
// states Kani Pixels v4 was trained on (kaggle/pixels_broad/pixels_tpu.py `otter`). Attention is causal, so a
// token's row does not depend on later tokens or padding. Uses the model's WebAssembly kernels when it has them.
export function otterStates(model, tokens, layers) {
  const { width: d, context, vocab_size: vocab } = model.config, w = model.weights;
  if (model.config.positions !== 'rope' || !(layers >= 1 && layers <= model.config.layers)) throw new Error('Unsupported caption model');
  if (!(tokens.length >= 1 && tokens.length <= context)) throw new Error('Caption is too long');
  const kernel = model.kernel && model.headWidth % 4 === 0 ? model.kernel : null;
  if (kernel) kernel.owner = {};  // any chat cache held in the kernel's key memory is no longer valid
  const size = context * d;
  const keys = Array.from({ length: layers }, (_, i) => kernel ? new Float32Array(kernel.f32.buffer, kernel.keys + i * size * 4, size) : new Float32Array(size));
  const values = Array.from({ length: layers }, (_, i) => kernel ? new Float32Array(kernel.f32.buffer, kernel.values + i * size * 4, size) : new Float32Array(size));
  const out = new Float32Array(tokens.length * d);
  tokens.forEach((token, position) => {
    if (!(Number.isInteger(token) && token >= 0 && token < vocab)) throw new Error('Invalid token ID');
    const x = Model.row(w.token, token, d);
    for (let layer = 0; layer < layers; layer++) {
      const prefix = `block${layer}.`, normalized = model.norm(x, prefix + 'norm1');
      const q = model.multiply(normalized, w[prefix + 'q'], d), k = model.multiply(normalized, w[prefix + 'k'], d);
      const v = model.multiply(normalized, w[prefix + 'v'], d);
      model.rotate(q, position); model.rotate(k, position);
      keys[layer].set(k, position * d); values[layer].set(v, position * d);
      const projected = model.multiply(model.attend(q, keys[layer], values[layer], layer, position, kernel), w[prefix + 'projection'], d);
      for (let i = 0; i < d; i++) x[i] += projected[i];
      const hidden = model.multiply(model.norm(x, prefix + 'norm2'), w[prefix + 'up'], 4 * d);
      for (let i = 0; i < hidden.length; i++) {
        const value = hidden[i];
        hidden[i] = 0.5 * value * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3)));
      }
      const down = model.multiply(hidden, w[prefix + 'down'], d);
      for (let i = 0; i < d; i++) x[i] += down[i];
    }
    out.set(x, position * d);
  });
  if (!out.every(Number.isFinite)) throw new Error('The caption reader produced invalid numbers');
  return out;
}
