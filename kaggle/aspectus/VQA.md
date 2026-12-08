# Aspectus visual questions

This candidate continues our own Aspectus 2 checkpoint. It does not use another model's weights, an OCR service, or a caption sent to a chat model. The image grid and question tokens both enter Aspectus's decoder.

The current published Aspectus 2 weights remain caption-only. Adding an `answer()` method does not give those weights question-answering ability. The browser refuses image questions for checkpoints without the trained `question-answer-v1` format.

## Run

```sh
.venv/bin/python kaggle/aspectus/build_vqa_kernel.py
kaggle kernels push -p kaggle/aspectus/vqa_kernel --accelerator NvidiaTeslaT4
kaggle kernels status keluscorp/kani-aspectus-visual-questions
```

Use the authenticated `keluscorp` Kaggle environment. The generated private kernel attaches the private `keluscorp/kani-aspectus-2-parent` dataset, containing our existing Aspectus 2 checkpoint, and downloads public training data directly on Kaggle. No large new training dataset or checkpoint needs to be downloaded to the Mac. It requests 6,000 optimizer updates, batch 4 with eight accumulation batches, and a nine-hour training limit. Preparation and evaluation take additional time; availability depends on Kaggle's free GPU queue and quota.

## Data and protocol

- Up to 8,000 COCO train2014 images and 600 val2014 images with [VQA v2 questions and human answers](https://visualqa.org/download.html). Credits: Antol et al., ICCV 2015; Goyal et al., CVPR 2017; COCO image contributors. Original annotation license metadata is saved with the dataset. Image licenses vary; consult [COCO terms](https://cocodataset.org/#termsofuse).
- 12,000 rendered practice images with multiple questions about arithmetic, shape counts/colors, relative bar heights, and printed words. These are basic exercises, not a general homework benchmark.
- Decoder input: `BOS + Question: {question}\nAnswer: + space + answer + EOS`. Loss covers the answer and EOS only. Overlong examples are rejected, not silently truncated.
- Whole images are fitted on white at 160 × 160 without flips or random crops. Small text and dense worksheets remain a serious limitation.
- Training/validation/test are separated by image. Rendered duplicates share one image identity and split; validation practice uses a different font/layout. Test examples are excluded from training and checkpoint selection.

## Validation and release

The run saves answer-token validation loss, a small per-category exact-match sample, and answers with the image blanked out. The latter checks image dependence; it is not an accuracy metric. Exact match here is not the official VQA consensus score.

`best.safetensors` is selected by validation loss. `latest.safetensors`, `baseline.json`, `evaluation.json`, and `status.json` are also saved. These are candidate weights; the run never deploys them. A stopped session currently restarts from the parent rather than resuming optimizer state.

Before release, assess unseen questions and images, compare against the parent, check image and question dependence, and inspect failures. Export only a selected trained checkpoint:

```sh
.venv/bin/python -m kelus.export_aspectus --model RUN/best.safetensors --out site/models/aspectus-vqa --name 'Kani Aspectus VQA (experimental)'
```

The exporter includes the run's tokenizer and question format. Publish its checksum-verified weights through the existing model host. `web/src/pictureRoute.mjs` routes questions to `models/aspectus-vqa-1/` and descriptions to the original `models/aspectus-2/` checkpoint. Do not label this a reliable homework solver based only on a lower loss.

## Local checks

```sh
.venv/bin/python -m unittest tests.test_aspectus_vqa
node --test cli/test/aspectus.test.mjs cli/test/attachments.test.mjs
npm --prefix web run build
```

The Python training smoke also runs when PyTorch is installed. It uses a tiny random model and checks candidate updates and parent preservation; it does not demonstrate learned homework ability.

## T4 numerical fix (2026-11-24)

The first VQA run failed at step zero: this TPU-trained parent has finite weights but its image encoder overflows float16. T4 runs now use float32; GPUs with native bfloat16 use bfloat16. Validation and generation use the same precision as training. A nonfinite baseline, answer loss, validation loss, or gradient norm stops the run before an optimizer update or release and records a failed status. The smaller microbatch keeps the effective batch at 32 without float16.

## Experimental browser release (2026-11-24)

Version 2 completed all 6,000 steps. The evaluated latest checkpoint has answer-token validation loss 1.3941; best-by-loss was 1.0119. On the 28-question validation spot check, latest answered 14 exactly, including all four chart and four shape examples. It answered none of the four arithmetic, four reading or four number examples correctly. This small validation check is not a held-out test benchmark or an estimate of general accuracy. The actual predictions are in `vqa-v2-result.json`.

The experimental browser export uses **latest**, whose generations were inspected, rather than substituting an unevaluated best-by-loss checkpoint. `export_kernel/` converts it on Kaggle CPU without downloading raw safetensors to the Mac. Its own trained weights remain on Kaggle; only the 200 MB int8 browser file is downloaded for release. Question replies show an experimental label and reading/counting/arithmetic limitations. Descriptions retain Aspectus 2.
