# Kani Pixels Broad v1 pilot

This continues our own 77.5M-parameter Pixels v3 image denoiser with a newly initialized caption encoder. The resulting model has 81,896,323 parameters. It uses our own 4,096-token BPE vocabulary, a four-layer text transformer, and caption conditioning throughout the existing U-Net. No external pretrained weights, CLIP, T5, or image-model API is used.

This is a 64×64 photo-generation experiment covering people, animals, everyday objects and scenes. It does not establish high-resolution quality, anime support, readable image text, or support for every style. The live face-only generator stays on its existing evaluated checkpoint while this candidate trains.

## Run

Private Kaggle kernel: <https://www.kaggle.com/code/keluscorp/kani-pixels-broad-v1>

Private own-parent dataset: <https://www.kaggle.com/datasets/keluscorp/kani-pixels-v3-parent>

Parent NPZ SHA-256: `6701e00fa0114a264fe771c920ee3edf4e590a34000d1f0a48ae9961b1972661`.

Build the script bundle locally:

```sh
.venv/bin/python kaggle/pixels_broad/build_kernel.py
kaggle kernels push -p kaggle/pixels_broad/kernel --accelerator NvidiaTeslaT4
```

Use the keluscorp credentials already configured for this task. Never put credentials in the bundle. The script requires a Kaggle GPU, tests a real forward/backward pass before downloading the corpus, and uses both T4s when two are assigned. Training uses FP32 on T4 and BF16 on newer supported GPUs. No long training job runs on the Mac.

Defaults: target 80,000 training photos; 1,000 held-out photos divided between validation and test; effective batch 32 (8 × 4 accumulation); learning rate 0.00005; up to 6,000 optimizer steps within a 9.5-hour session budget including data preparation. Downloads stop after 1.5 hours. Actual accepted counts, category coverage and failures determine whether training can proceed; target counts are not claims of completion.

## Data and evaluation

[COCO 2017](https://cocodataset.org/#download) supplies human captions and object annotations. Each accepted image retains its source URL, attribution and original image-license metadata in `broad-data/index.jsonl`. Images are deduplicated by resized pixel hash across all splits; held-out images are processed first. Full images are padded to square instead of cropped; no horizontal flips are applied because captions can mention direction. The caption context is 96 tokens, with long captions truncated to fit. Training samples different captions for each image and drops captions 15% of the time for classifier-free guidance.

The model reuses our existing [EDM](https://github.com/NVlabs/edm)-style preconditioning and Heun sampler. That reference supplies the method, not pretrained weights.

Validation uses repeatable noise and compares matched captions against shuffled captions. Grids use eight fixed prompts with the same random seed to expose prompt sensitivity. Nonfinite losses, gradients and samples fail the run. Denoising loss and differences between prompts do not prove that the generated images are useful; inspect samples and unseen prompts before any release. `released` remains `false` throughout this experiment.

Outputs remain on Kaggle: resumable `checkpoint.pt`, `config.json`, our `tokenizer.json`, baseline/validation logs, `test.json`, sample grids, `status.json`, and candidate `kani-pixels-broad.npz`. Do not download the NPZ automatically onto this low-storage Mac.

To resume inside a GPU environment, attach the previous private output and pass its matching data folder and checkpoint:

```sh
python train.py --parent /path/to/kani-pixels-v3.npz \
  --tokenizer /path/to/tokenizer.json --data /path/to/broad-data \
  --resume /path/to/checkpoint.pt --out /kaggle/working/pixels-broad
```

Resume checks the data-index digest, architecture and optimizer settings; restores optimizer, EMA, step count and random states; and refuses mismatched data. The data folder must include the images, index and manifest.

To submit a separate private continuation on KelusCorp while preserving the previous run:

```sh
python3 kaggle/pixels_broad/build_kernel.py --resume-from keluscorp/kani-pixels-broad-v1
kaggle kernels push -p kaggle/pixels_broad/resume_kernel --accelerator NvidiaTeslaT4
```

The continuation attaches the previous notebook output, requires exactly one checkpoint and its complete prepared corpus, and runs the tiny model regression checks on Kaggle before restoring training. It does not download photos again or silently restart from the parent. The target remains 6,000 total steps, with the same optimizer settings. Checkpoints now save every 100 steps. Progress logs include host/GPU memory and the remaining session budget; that budget is not an estimated completion time. Large outputs stay on Kaggle.

Kaggle rejects notebook-source attachments for some failed runs. In that case, submit a recovery using short-lived signed output links:

```sh
python3 kaggle/pixels_broad/build_kernel.py --resume-from keluscorp/kani-pixels-broad-v1 --recover-outputs
```

This reads output links through the authenticated Kaggle API, submits the private GPU continuation from a temporary bundle, and removes that local bundle afterward. No API token is embedded. The GPU worker streams the old checkpoint and prepared corpus from Kaggle; the Mac receives no model or image-data files. Do not commit signed recovery links. Model and optimizer compatibility checks still run before training.

Local checks use a tiny U-Net to exercise caption order, conditioning, real gradients, parent compatibility, checkpoint reload and repeatable held-out evaluation. A separate preflight with the actual 81.9M model produced finite outputs and text gradients before submission.

# Kani Pixels Broad v4 (TPU)

v1-v3 never learned to follow captions. v3 added cross-attention, and after 6,000 steps (192k pictures, batch 32, one T4) the right caption still lowered held-out loss by only 0.07% (0.2% at sigma 2.5). Every prompt drew the same field-and-road scene. v4 changes the text reader, the data and the hardware:

- **Text:** captions are read by the first 16 blocks of our own **Kani Otter 4.13** (306M, trained from scratch by Kelus Corp.), frozen. The U-Net learns cross-attention into Otter's states, plus their mean added to the noise embedding. Still no external pretrained weights.
- **Data:** the captioned photo parts built for Kani Aspectus: COCO, Megalith, PD12M, DOCCI and Open Images narratives, millions of pictures instead of 80k. DiffusionDB (AI-made pictures) is left out. Only `train` rows are trained on; validation rows measure; test rows never reach Kaggle.
- **Hardware:** `pixels_tpu.py`, pure JAX on a Kaggle TPU v5e-8 (data parallel), batch 256, bf16 matrix products, AdamW. The step count and cosine decay are planned from the measured speed (`--plan-hours`).

The U-Net keeps the Pixels v3 architecture and PyTorch names and layouts, and is warm-started from the parent. New `text_*` layers start silent: cross-attention outputs are zero-initialized.

Kaggle (account hashtagpro, private):

- `hashtagpro/kani-pixels-tpu-code`: `pixels_tpu.py`, `aspectus_tpu.py`, `kelus/tokenizer.py`.
- `hashtagpro/kani-pixels-tpu-weights`: `kani-otter-4-13.npz` (= `checkpoints/kani-otter-4-13-release.npz`) and the `kani-pixels-v3` parent.
- Kernel `tpu_kernel/`: `kaggle kernels push -p kaggle/pixels_broad/tpu_kernel --accelerator TpuV5E8`. For session 2, add `hashtagpro/kani-pixels-broad-v4` to its own `kernel_sources`; training continues from `pixels-broad-v4/checkpoint.npz`.

Measurements every 2,000 steps (`metrics.jsonl`) compare matched and other-picture caption losses on COCO and Megalith validation rows, at the usual noise levels and at sigma 2.5, with fixed noise each time. Sample grids show the 8 prompts twice; each row uses one starting noise, so only the caption differs across a row. `status.json` ends with `captions_matter` (gap ≥ 1%, or ≥ 5% at sigma 2.5) and `released: false`.

Local checks (CPU, `tests/test_pixels_tpu.py`, needs jax + torch):

- JAX Otter states give the same logits as `kelus/model.py`.
- The JAX U-Net matches the PyTorch `CaptionUNet` (1e-4).
- New cross-attention starts silent.
- A tiny bf16 run trains, measures, draws, exports, and continues from its checkpoint.

A CPU compile of one chip's share at full size (batch 32) estimated about 10 GB of the 16 GB HBM per chip.

## On Modal instead (one H100)

`modal_pixels.py` runs the same `pixels_tpu.py` on one H100 (JAX CUDA), batch 128, from the Modal volume `kani-pixels`. A 5-hour session is about $26 of Modal's $30 free month. Picture parts are copied from the Aspectus data kernels' Kaggle outputs through short-lived signed links that this Mac asks Kaggle for; no Kaggle token goes to Modal. Steps are in the file's docstring.
