"""Generate an actual video from a trained Kani Video checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

from model import VideoUNet, sample


def save_video(clip, path, fps=8):
    path = Path(path)
    frames = ((clip[0].permute(1, 2, 3, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    t, h, w, _ = frames.shape
    result = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                             '-video_size', f'{w}x{h}', '-framerate', str(fps), '-i', 'pipe:0', '-an',
                             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(path)], input=frames.tobytes(), capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError('MP4 export failed: ' + result.stderr.decode(errors='replace')[-1000:])
    images = [Image.fromarray(frame).resize((w * 3, h * 3), Image.Resampling.NEAREST) for frame in frames]
    images[0].save(path.with_suffix('.gif'), save_all=True, append_images=images[1:], duration=round(1000/fps), loop=0)
    selected = frames[np.linspace(0, t - 1, 8).round().astype(int)]
    Image.fromarray(np.concatenate(list(selected), axis=1)).resize((w * 8 * 2, h * 2), Image.Resampling.NEAREST).save(path.with_suffix('.png'))
    return dict(frames=t, fps=fps, duration_seconds=t/fps,
                adjacent_frame_mae=float(np.abs(np.diff(frames.astype(np.float32)/255, axis=0)).mean()),
                pixel_std=float(frames.std()), unique_frames=len({frame.tobytes() for frame in frames}))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', type=Path, required=True); p.add_argument('--cluster', required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--seed', type=int, default=811); p.add_argument('--steps', type=int, default=32)
    p.add_argument('--guidance', type=float, default=2., help='classifier-free guidance; 3 gave less speckle on grow-v1')
    a = p.parse_args()
    config = json.loads((a.model/'config.json').read_text())
    if a.cluster not in config['clusters']:
        p.error('Choose a trained cluster: ' + ', '.join(config['clusters']))
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = VideoUNet(config).to(device)
    model.load_state_dict(load_file(str(a.model/'best.safetensors'), device=device))
    clip = sample(model, config['clusters'].index(a.cluster), a.steps, guidance=a.guidance, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(save_video(clip, a.out, config['fps'])))


if __name__ == '__main__':
    main()
