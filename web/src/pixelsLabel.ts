// Progress text for Kani Pixels (chat on the site and in the Android app).
export interface PixelsProgress { phase: string; current: number; total: number }

export function pixelsLabel({ phase, current, total }: PixelsProgress) {
  const percent = Math.round(current / Math.max(1, total) * 100);
  return phase === 'download' ? `Downloading Kani Pixels v4 (173 MB, first use) · ${percent}%`
    : phase === 'reader' ? `Downloading the prompt reader, Kani Otter 4.13 (293 MB, first use) · ${percent}%`
    : phase === 'upscaler' ? `Downloading the 1080p upscalers (53 MB, first use) · ${percent}%`
    : phase === 'generate' ? `Drawing · step ${current} of ${total}`
    : phase === 'sharpen' ? `Sharpening to 448 × 256 · step ${current} of ${total}`
    : phase === 'enlarge' ? `Enlarging to 1792 × 1024 · part ${current + 1} of ${total}`
    : phase === 'finish' ? 'Finishing at 1920 × 1080…' : 'Getting the picture model ready…';
}
