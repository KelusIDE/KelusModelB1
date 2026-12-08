// Helpers for the Kani Pixels upscalers (kaggle/pixels_sr/train_sr.py): PyTorch-matching bicubic enlargement and the
// tile plan sr2 runs on (whole pictures at 1024 x 1792 need too much GPU memory on phones).

const A = -0.75;  // PyTorch's bicubic coefficient
function cubic(t) {
  const x = Math.abs(t);
  return x <= 1 ? ((A + 2) * x - (A + 3)) * x * x + 1 : x < 2 ? ((A * x - 5 * A) * x + 8 * A) * x - 4 * A : 0;
}

/** F.interpolate(x, scale_factor=factor, mode='bicubic', align_corners=False).clamp(-1, 1) for planar [3, h, w] pixels. */
export function enlarge(pixels, height, width, factor = 4) {
  const H = height * factor, W = width * factor, out = new Float32Array(3 * H * W);
  const taps = (size, length) => Array.from({ length: size * factor }, (_, o) => {
    const source = (o + 0.5) / factor - 0.5, base = Math.floor(source), t = source - base;
    return [-1, 0, 1, 2].map(k => [Math.min(length - 1, Math.max(0, base + k)), cubic(k - t)]);
  });
  const rows = taps(height, height), cols = taps(width, width), line = new Float32Array(W);
  for (let c = 0; c < 3; c++) {
    const plane = pixels.subarray(c * height * width, (c + 1) * height * width), target = c * H * W;
    for (let y = 0; y < H; y++) {
      line.fill(0);
      for (const [row, wy] of rows[y]) {
        const offset = row * width;
        for (let x = 0; x < W; x++) {
          let sum = 0;
          for (const [col, wx] of cols[x]) sum += plane[offset + col] * wx;
          line[x] += wy * sum;
        }
      }
      for (let x = 0; x < W; x++) out[target + y * W + x] = Math.max(-1, Math.min(1, line[x]));
    }
  }
  return out;
}

/** 2 x 2 tiles over an h x w picture, each with up to `pad` pixels of context: {top, bottom, left, right} cores plus padded bounds. */
export function tiles(height, width, pad = 32) {
  const plan = [];
  for (const [r0, r1] of [[0, height >> 1], [height >> 1, height]]) {
    for (const [c0, c1] of [[0, width >> 1], [width >> 1, width]]) {
      plan.push({ r0, r1, c0, c1, a: Math.max(0, r0 - pad), b: Math.min(height, r1 + pad), l: Math.max(0, c0 - pad), r: Math.min(width, c1 + pad) });
    }
  }
  return plan;
}

/** Copies rows a..b, columns l..r of a planar [3, h, w] picture. */
export function crop(pixels, height, width, { a, b, l, r }) {
  const h = b - a, w = r - l, out = new Float32Array(3 * h * w);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < h; y++) out.set(pixels.subarray(c * height * width + (a + y) * width + l, c * height * width + (a + y) * width + r), c * h * w + y * w);
  }
  return out;
}

/** Writes the core of an upscaled tile (planar [3, (b - a) * s, (r - l) * s]) into the planar [3, H, W] result. */
export function place(result, H, W, tile, piece, s = 4) {
  const { r0, r1, c0, c1, a, b, l, r } = tile, w = (r - l) * s, h = (b - a) * s;
  for (let c = 0; c < 3; c++) {
    for (let y = r0 * s; y < r1 * s; y++) {
      const from = c * h * w + (y - a * s) * w + (c0 - l) * s;
      result.set(piece.subarray(from, from + (c1 - c0) * s), c * H * W + y * W + c0 * s);
    }
  }
}

/** Planar [3, h, w] pixels in [-1, 1] -> RGBA bytes. */
export function rgbaOf(pixels, height, width) {
  const plane = height * width, out = new Uint8ClampedArray(plane * 4);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.round((Math.max(-1, Math.min(1, pixels[c * plane + i])) + 1) * 127.5);
    out[i * 4 + 3] = 255;
  }
  return out;
}

// Unsharp mask on RGBA bytes in place (like Pillow's UnsharpMask with threshold 2): pixel + amount * (pixel - gaussian blur).
export function sharpenRgba(data, width, height, amount, sigma = 2) {
  const radius = Math.max(1, Math.ceil(3 * sigma)), kernel = new Float32Array(2 * radius + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) sum += kernel[i + radius] = Math.exp(-(i * i) / (2 * sigma * sigma));
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;
  const plane = width * height, row = new Float32Array(plane), blur = new Float32Array(plane);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      let v = 0;
      for (let k = -radius; k <= radius; k++) v += kernel[k + radius] * data[(y * width + Math.min(width - 1, Math.max(0, x + k))) * 4 + c];
      row[y * width + x] = v;
    }
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      let v = 0;
      for (let k = -radius; k <= radius; k++) v += kernel[k + radius] * row[Math.min(height - 1, Math.max(0, y + k)) * width + x];
      blur[y * width + x] = v;
    }
    for (let i = 0; i < plane; i++) {
      const p = data[i * 4 + c], diff = p - blur[i];
      if (Math.abs(diff) >= 2) data[i * 4 + c] = Math.max(0, Math.min(255, Math.round(p + amount * diff)));
    }
  }
  return data;
}
