import { validatePicture, imagePlacement } from './picture-job.mjs';

export async function picturePreview(file: File): Promise<string> {
  validatePicture(file);
  const url = URL.createObjectURL(file), image = new Image();
  try {
    await new Promise<void>((resolve, reject) => { image.onload = () => resolve(); image.onerror = () => reject(new Error('That image could not be opened. Try a PNG or JPEG.')); image.src = url; });
    if (image.naturalWidth * image.naturalHeight > 24_000_000) throw new Error('Choose a smaller image, under 24 megapixels.');
    const canvas = document.createElement('canvas'); canvas.width = 320; canvas.height = 320;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Image preview is unavailable.');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, 320, 320);
    const [x, y, w, h] = imagePlacement(image.naturalWidth, image.naturalHeight, 320, 'contain');
    ctx.drawImage(image, x, y, w, h);
    return canvas.toDataURL('image/jpeg', 0.8);
  } finally { URL.revokeObjectURL(url); }
}
