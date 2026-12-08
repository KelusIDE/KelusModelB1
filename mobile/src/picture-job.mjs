import { pictureRoute } from '../../web/src/pictureRoute.mjs';

export const MAX_PICTURE_BYTES = 8 * 1024 * 1024;
export function validatePicture(file) {
  if (!(file instanceof Blob) || !/^image\/(?:png|jpeg|webp|gif)$/.test(file.type)) throw new Error('Choose a PNG, JPEG, WebP or GIF image.');
  if (!file.size || file.size > MAX_PICTURE_BYTES) throw new Error('Choose an image under 8 MB.');
}

export function imagePlacement(width, height, size, fit) {
  if (![width, height, size].every(n => Number.isFinite(n) && n > 0)) throw new Error('That image has no usable dimensions.');
  const scale = fit === 'contain' ? Math.min(size / width, size / height) : Math.max(size / width, size / height);
  const w = width * scale, h = height * scale;
  return [(size - w) / 2, (size - h) / 2, w, h];
}

export async function decodePicture(file, size, fit) {
  const bitmap = await createImageBitmap(file);
  try {
    if (bitmap.width * bitmap.height > 24_000_000) throw new Error('Choose a smaller image, under 24 megapixels.');
    const canvas = new OffscreenCanvas(size, size), ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('This Android WebView cannot open images. Update Android System WebView and try again.');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, size, size);
    ctx.drawImage(bitmap, ...imagePlacement(bitmap.width, bitmap.height, size, fit));
    const rgba = ctx.getImageData(0, 0, size, size).data, rgb = new Uint8Array(size * size * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
    return rgb;
  } finally { bitmap.close(); }
}

export async function runPicture({ id, file, question }, { load, send, decode = decodePicture }) {
  try {
    validatePicture(file);
    if (typeof question !== 'string') throw new Error('The image question must be text.');
    const route = pictureRoute(question);
    if (question.length > 6000) throw new Error('Keep the image question under 6,000 characters.');
    send({ type: 'status', id, label: 'Opening Aspectus. First use downloads about 200 MB; cached weights stay on this device.', progress: 0 });
    const model = await load(route.base, progress => send({ type: 'status', id, label: 'Downloading Aspectus…', progress }));
    send({ type: 'status', id, label: route.question ? 'Looking at your image and question…' : 'Describing your image…', progress: 100 });
    const pixels = await decode(file, model.config.image_size, route.question ? 'contain' : 'cover');
    const text = route.question
      ? model.answer(pixels, question.trim(), { maxTokens: 110 }).trim()
      : model.look(pixels, { style: 'caption', beam: 5, maxTokens: 110 }).description.trim();
    if (!text) throw new Error('Aspectus did not produce an answer. Try a clearer image or paste the question as text.');
    send({ type: 'result', id, text, source: route.source });
  } catch (error) {
    send({ type: 'error', id, error: error instanceof Error ? error.message : 'The image could not be answered.' });
  }
}
