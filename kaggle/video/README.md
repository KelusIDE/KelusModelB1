# Kani Video Bora v1

A first category-conditioned RGB video diffusion model using [Ami1ne/Bora](https://huggingface.co/datasets/Ami1ne/Bora), pinned to revision `0dc571b9a014750663ffe20aa159e84223a98e8f`. It reuses the project's image U-Net architecture and EDM formulation, adding temporal convolutions after every residual block and learned frame positions. All 82,075,011 parameters start from random initialization. There is no external pretrained model, text encoder, VAE or latent video tokenizer.

The standardized `clips_256` collection has 55,634 verified clips in 56 manifest parts at this revision: 37 frames at 8fps and 256×256 pixels. The older `clips_manifest.csv` lists files that are absent from its corresponding `clips` directory; this experiment uses the newer standardized manifests instead. Metadata categories are mapped to the dataset card's 12 motion clusters. The initial selection targets 320 training clips and 24 clips in each held-out split per cluster: 4,416 clips before decoding failures, hard-cut/blank rejection and exact deduplication. Source assets contribute at most two windows per category/split. Preparation refuses to proceed if any category loses too much coverage.

Clips are area-resized to 64×64. Training takes a contiguous random 16-frame window (two seconds at 8fps) from each clip; evaluation uses its central window. There are no time reversals or independent per-frame augmentations. All clips from the same original source asset are assigned together to train, validation or test. Exact decoded duplicates are reserved for held-out splits before training. Source, license, original URL, category, description and preprocessing are retained in the prepared index. Bora has mixed per-item licenses, not a blanket open-source license.

The first private run is [keluscorp/kani-video-bora-v1](https://www.kaggle.com/code/keluscorp/kani-video-bora-v1): two T4 GPUs, float32 with gradient checkpointing, one video per GPU, accumulation two (effective batch four), AdamW, 200-step warmup and cosine learning-rate decay. The target is 6,000 optimizer steps with up to seven training hours after preparation. The wrapper leaves time for final evaluation and sampling. A time-budget stop reports `time_limit`, not completion of all steps. Loss and ETA appear in live JSON logs. Training is cloud-only; no bulk video or weight downloads go to the Mac.

EMA validation denoising loss selects `best.safetensors`; test data never selects weights. `checkpoint.pt` retains model, EMA, optimizer and step for continuation with the same architecture and data using `--resume`. The step target can be extended; architecture and data changes are rejected. Resume starts a fresh shuffled data iterator rather than restoring the exact preceding sample order. It retains the parent's best EMA and validation report even if the new phase never improves. Checkpoints are saved after the first step of a phase, every 500 steps and at the training limit. Nonfinite losses or gradients abort without overwriting the last good save.

The first run finished 6,000 steps. Its 3,746 training clips and 287/285 validation/test clips passed preparation. Validation denoising loss fell from 1.2524 after step one to 0.1220 at step 6,000. Test loss was 0.1483 versus 0.1514 with wrong category labels: a small conditioning advantage, not proof of good generation. Preview frames remained blurry and texture-like. The next private run, `keluscorp/kani-video-bora-resume-v1`, reuses the attached checkpoint, optimizer, EMA and prepared clips on Kaggle. It targets step 18,000 (12,000 additional updates), with up to seven training hours and a fresh 200-step warmup toward a lower peak learning rate of 0.00003. It keeps the same evaluation protocol and preserves the original run for comparison.

```sh
python3 kaggle/video/build_kernel.py --resume-from keluscorp/kani-video-bora-v1 --target-steps 18000
kaggle kernels push -p kaggle/video/resume_kernel --accelerator NvidiaTeslaT4
```

Training setup after the continuation. The first run used 1.6 GB of each T4's 15 GB (one video per GPU, float32, recomputed activations), and only 3,746 of about 17,900 usable training clips. Two follow-ups address that:

- `keluscorp/kani-video-bora-data-v2` (CPU only, no GPU quota) grows the training split to at most 1,500 clips per category (about 13,800 planned before rejections) with `grow_data.py`. It copies the parent's rows and clips unchanged, then adds new training clips from the same pinned manifests and the same per-category shuffle, so the bigger pick is a superset of the old one. Validation and test clips stay byte-identical (`heldout_sha256` in the manifest), and new clips are deduplicated against every parent clip.
- `keluscorp/kani-video-bora-grow-v1` resumes the continuation's checkpoint on the grown corpus with `train.py --new-data`, which only accepts a corpus whose manifest names the checkpoint's corpus as its parent and whose held-out clips match. Before training, `bench.py` times real steps on one GPU for float16 autocast or float32, 1/2/4 videos per GPU and with or without activation recomputation, and picks the fastest setting that fits under 11.5 GB and stays finite (float16 must be 15% faster than float32). Effective batch is 8; the step target is set from the measured speed to fill the session. In float16, overflowing steps are skipped by the loss scaler and 50 overflows in a row stop the run; the wrapper then continues the same phase in float32 from the newest save.

```sh
.venv/bin/python -m unittest test_video          # from kaggle/video
python3 kaggle/video/build_kernel.py --grow-data-from keluscorp/kani-video-bora-v1 --train-cap 1500
kaggle kernels push -p kaggle/video/data_kernel
python3 kaggle/video/build_kernel.py --chain keluscorp/kani-video-bora-continue-v1 keluscorp/kani-video-bora-data-v2 \
  --new-data --lr 1e-4 --slug kani-video-bora-grow-v1
kaggle kernels push -p kaggle/video/chain_kernel --accelerator NvidiaTeslaT4
```

Later sessions chain the same way without `--new-data`, attaching the previous run and `kani-video-bora-data-v2`. A kernel's slug comes from its title, so the builder keeps them in step (the continuation pushed as `kani-video-bora-continue-v1`, not `-resume-v1`). `training-runs/video-bora-v1/chain.sh` waits for both parents, pushes the grow run once and downloads only small results.

Results so far (EMA weights chosen by validation loss; test clips never choose weights):

| Run | Steps | Validation loss | Test loss | Test loss, wrong category |
| :--- | ---: | ---: | ---: | ---: |
| `kani-video-bora-v1` | 6,000 | 0.1220 | 0.1483 | 0.1514 |
| `kani-video-bora-continue-v1` | 18,000 | 0.0893 | 0.0999 | 0.0988 |
| `kani-video-bora-grow-v1` (data-v2, 12,814 training clips) | 31,627 | 0.0780 | 0.0842 | 0.0854 |
| `kani-video-bora-grow-v2` (same data, learning rate 0.00005) | 45,151 | 0.0747 | 0.0803 | 0.0810 |
| `kani-video-bora-grow-v3` (same data, learning rate 0.00003) | 59,117 | 0.0728 | 0.0784 | 0.0792 |

grow-v1 picked float16, two videos per GPU and no recomputation (0.68 s per step per GPU) and skipped 5 overflowing steps. Its samples hold a steady scene layout over the two seconds, but the 64px frames carry fine speckle and the categories look alike: the wrong-label test loss is barely worse. In a one-seed sweep, `sample.py --guidance 3` gave slightly less speckle and flicker than the default 2; more steps, guidance limited to middle noise levels and stochastic sampling did not help. grow-v2 lowered both losses a little more. Its clips read as clear scenes (an underwater seed shows coral and rocks), but the category gap is still small, so the model mostly ignores its label. grow-v3 continued at learning rate 0.00003 and gained a little more; the wrong-category loss is still almost the same, so better category conditioning needs a change to the data or the model rather than more steps.

## Bora Upscale: 64 → 256 video upscaler

Enlarging Bora frames one at a time with the Pixels picture upscalers, which learned from still photos, turns the base model's speckle into brush-stroke texture. `upscale_train.py` trains a separate 25,316,355-parameter video upscaler from random weights. An EDM U-Net sees the noisy 256px clip beside the bicubic-enlarged 64px clip, with 2D convolutions inside each frame and 1D convolutions plus attention across frames, so added detail stays consistent from frame to frame. It learns from real Bora 256px clips shrunk to 64px with a box average (within about 2/255 of the ffmpeg area scaler used for the base data). Noise of a known level is added to the 64px input while training (0 to 0.3) and at use (0.1), so the model reads speckle as noise rather than detail.

Data: up to 200 clips per category from training assets only (`data.split_for`), at most two per source asset, and 48 validation clips; test assets are never loaded. Training uses random 8-frame 128×128 crops. The network is convolutional in space and time, so it upscales whole 16 × 64 × 64 clips. A trial step halves the batch if it does not fit in GPU memory. The run reports validation loss and, on full-size validation clips, PSNR, fine detail and frame-to-frame change against the real clip and a bicubic enlargement.

```sh
.venv/bin/python -m unittest test_upscale          # from kaggle/video
python3 kaggle/video/build_upscale_kernel.py
kaggle kernels push -p kaggle/video/upscale_kernel --accelerator NvidiaTeslaT4
```

The first run is `hashtagpro/kani-video-bora-upscale-v1`: two T4 GPUs, float16, batch 8, activation recomputation and 7.5 hours. Its first attempt ran out of GPU memory without recomputation; the trial step now guards against that. The second attempt reached step 8,100 (validation loss 0.0703 at step 8,000) and was then killed without an error message.

`hashtagpro/kani-video-bora-upscale-v2` resumed from that attempt's step-7,723 checkpoint, uploaded as a private dataset (`--resume-dataset`) because Kaggle cannot attach the output of a version that ended in an error. Training clips now live in a file on disk instead of in RAM. The log showed the process's memory still growing by about 2.25 GiB per 1,000 steps, which explains the earlier kill. At step 18,900 free memory fell below `--min-free-gib`, and the run saved and finished cleanly.

| Full-size validation clips | Upscaler (step 18,900) | Bicubic | Real 256px clip |
| :--- | ---: | ---: | ---: |
| Fine detail | 0.0337 | 0.0112 | 0.0544 |
| Frame-to-frame change (flicker) | 0.0487 | 0.0416 | 0.0492 |
| PSNR against the real clip | 30.41 dB | 31.33 dB | |

Best validation loss was 0.0630. The upscaler draws about three times the fine detail of bicubic, and its flicker matches real video. A slightly lower PSNR than bicubic is expected from a model that adds detail. On Bora samples it removes the painted look, though clips stay soft because the 64px base frames hold little detail. The next run releases freed heap memory every 100 steps (`malloc_trim`) and caps glibc's memory arenas, which should stop the growth.

Every 1,000 steps produces a preview. At the end, all 12 categories receive MP4, animated GIF and contact-sheet samples using one fixed seed. Evaluation compares matching and wrong category labels with identical noise. Frame-motion summaries detect completely static output but do not establish motion realism, semantic accuracy or video quality. Watch the samples yourself before you use a run's weights.

```sh
.venv/bin/python kaggle/video/test_video.py -v
python3 kaggle/video/build_kernel.py
kaggle kernels push -p kaggle/video/kernel --accelerator NvidiaTeslaT4
kaggle kernels status keluscorp/kani-video-bora-v1
kaggle kernels logs --follow keluscorp/kani-video-bora-v1
```

To sample a trained output directory:

```sh
.venv/bin/python kaggle/video/sample.py --model PATH_TO_TRAINED_OUTPUT \
  --cluster fluid_liquid --seed 811 --out water.mp4
```

The accepted categories are `animal_motion`, `fire_smoke`, `fluid_liquid`, `granular_soft`, `human_motion`, `nature_weather_time`, `optical_abstract`, `rigid_mechanical`, `space`, `underwater`, `urban_architecture`, and `vehicles_transport`. Conditioning is category identity; this version does not claim arbitrary text-to-video support. Starting from scratch at 64px on a single Kaggle session is a feasibility experiment, with substantial quality and generalization limits.
