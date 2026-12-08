# Kani Seal 3

Development codename: **Kani B2:10F**. Branding changes do not change the loaded checkpoint.

Previously branded Kelus Model B1. The measurements below describe the existing
**B1 v3 checkpoint**; the name update does not change its weights or measured
capabilities. Older checkpoints may still generate their original B1 identity.

**Status:** Experimental narrow model. Reliable on its practiced chat replies, coding concepts, and short code snippets, including new wording for them. It is not a general assistant: unfamiliar slang, open-ended chat, and anything outside the practice topics still fail.

| Property | Selected checkpoint |
|---|---|
| File | `checkpoints/b1-v3.best.npz` (browser copy: `site/model/`, https://kani.kelus.org) |
| Weights | Random initialization, seed 42; trained locally |
| License | Apache-2.0 for the project's rights in released B1 weights and original code; preserve applicable notices. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [LICENSING.md](LICENSING.md) for scope and third-party exceptions. |
| Pretrained weights / external model API | None |
| Parameters | 431,424 |
| Architecture | 3 pre-LN causal transformer blocks; width 96; 4 heads; GELU MLP; rotary positions; token embeddings tied to the output layer; dropout 0.1 during training |
| Tokenizer | Own byte-pair encoding v2, 1,024 IDs including 5 special IDs; a code fence and its language tag form one piece; lossless UTF-8 byte fallback |
| Context | 256 BPE tokens; the app keeps at most one earlier exchange |
| Corpus | Original synthetic curriculum v3 (`data/make_v3.py`): 37,075 train / 1,160 validation conversations, 1,890,217 BPE tokens |
| Selected step | 10,000 of 12,000 (lowest full-validation loss, 0.00495 nats per token) |
| Optimization | Our AdamW; batch 16; LR 0.0015 with warmup/cosine; weight decay 0.01; gradient clipping 1 |
| Compute | About 24 minutes on an Apple M4 CPU, NumPy only |

## What it can do

- Chat replies for 20 intents: greetings, identity, thanks, goodbye, clarification, corrections, help, abilities, training, limits, debugging, learning, a joke, Minecraft, and out-of-scope requests.
- Explanations of 20 programming concepts, and a code example as a follow-up ("show me an example").
- 24 Python snippets, including fibonacci, factorial, primes, min/max, average, palindromes, temperature conversion, and fizzbuzz, plus 4 JavaScript snippets.
- An honest decline for specific programs it has not learned ("make me a snake game"), instead of asking again what to build.

Arithmetic and date/time questions are answered by labeled local helpers, not by the model.

## Results

All checks use temperature 0. Reports with every raw reply are in [reports/benchmark/](reports/benchmark/).

| Check | b1-conversation (original, 554K) | b1-current (repair, 554K) | **B1 v3 (431K)** |
|---|---:|---:|---:|
| Held-out probes, all | 72/199 (36%) | 81/199 (41%) | **158/199 (79%)** |
| · chat wording | 58/115 | 62/115 | 75/115 |
| · concept wording | 8/43 | 12/43 | 42/43 |
| · code requests | 4/31 | 4/31 | 31/31 |
| · two-turn | 2/10 | 3/10 | 10/10 |
| Context regression (not held out) | 146/184 | 164/184 | **179/184** |
| Original suite: bug regressions | 5/5 | 5/5 | 5/5 |
| Original suite: reported screenshot sequence | 5/5 | 5/5 | 5/5 |
| Original suite: new wordings | 9/15 | 13/15 | 12/15 |
| Repair suite: app sequence / probes | 5/8, 3/6 | 8/8, 5/6 | 8/8, 5/6 |

**How to read this.** The 199 probes in `kelus/probes.py` are hand-written new phrasings of *practiced topics*. Chat probes must return the exact canonical reply, and Python function probes are checked by a bounded AST interpreter. Training data is decontaminated against every probe and the older suites: exact matches, prompts containing a probe, and prompts asking for the same content words are removed (1,288 prompts). The probes and curriculum v3 were written by the same author in the same session, so the v3 probe score is optimistic. The original and repair suites were written earlier by someone else, and on those v3 is about level with b1-current. It gains code wording and loses some greeting wordings. The context check reuses trained messages (`hi!`, `thanks`, `bye`…) after 23 kinds of earlier exchange; it measures whether history hijacks the answer, which caused the originally reported bug.

## New-program readiness

The user requested new programs and websites, beyond practiced snippets. `python3 -m kelus.code_readiness` tests four small new specifications (three inputs, cubing, tax calculation, and a requested function name) with the existing bounded AST interpreter. v3 passes **0/4**. For a single-file counter website it produces a JavaScript square function instead; all five HTML/CSS/JavaScript structure checks fail. Browser behavior is not tested. Raw results: [reports/code-readiness-v3.json](reports/code-readiness-v3.json). These are disclosed development probes, not a standardized benchmark.

The 37,075 training conversations contain 53,561 supervised assistant turns but only **84 distinct supervised answer texts**. The number of prompt variations and training steps therefore overstates the diversity of tasks learned. More steps on this unchanged curriculum do not constitute broad code pretraining.

## Known failures

At greedy decoding B1 v3 still:

- Misreads slang and wording outside its vocabulary: "howdy", "cya", "wut", "peace out", "cheers!", and "i'm confused" get unrelated canned replies.
- Answers some questions about itself with the wrong canned reply ("who am i talking to?" → goodbye; "are you connected to openai?" → square function).
- Treats some debugging reports as requests for help building ("i got an error").
- Occasionally lets a previous "I generate text only…" reply capture the next greeting.
- Gives a canned reply, never an open-ended answer: it cannot write programs outside its snippet list, explain topics outside its 20 concepts, or reason about your code.

It never runs code, browses, edits files, or remembers chats.

## Changes from the previous model

- **Tokenizer fix.** BPE v1 split ```` ``` ```` into three single-backtick tokens, so an opening fence looked like a closing one, and unfamiliar code requests often ended right after ```` ``` ````. v2 keeps ```` ```python ```` as one piece.
- **Curriculum v3.** More phrasings per intent, plural and alias concept forms, compositional code requests, typo/casing noise, one-earlier-exchange histories, corrections after wrong replies (context only), new snippets, and declines for unknown programs.
- **Architecture.** Rotary positions, tied embeddings, and dropout. A comparison on the same data favored this over the original layout (learned positions, separate output matrix) on held-out probes and validation loss, with 22% fewer parameters. A wider 920K-parameter variant trained more slowly and scored worse on the context check after the same wall-clock time.
- **Inference.** Key/value cache: about 2,400 tokens/s versus 60 before, identical output.
- **Evaluation.** The AST checker now accepts plain f-strings, `/`, `max`, and `min`. Before, it marked the correct `greet` function as wrong.

## Earlier checkpoints

- `b1-demo.npz`: 90,048-parameter byte model on 94 examples; memorized and produced gibberish on variations.
- `b1-conversation.best.npz`: 554,304 parameters, curriculum v1 (5,875 conversations), step 4,000. It was the default before v3.
- `b1-refined.*`: final-reply-only refinement; did not improve validation.
- `b1-repair*.npz`, `b1-current.npz`: continued training on repair curricula (`data/make_repair*.py`) for corrections and short chat; `b1-current` is the best of these.

Earlier reports (`reports/b1-before.json`, `reports/b1-after.json`, `reports/b1-*-app.json`) are kept unchanged.

## Intended use

Study and extend a complete local pipeline: tokenizer → transformer → loss → custom gradients → optimizer → checkpoint → chat, in Python and in the browser. Use the practiced topics and inspect the reported failures. Generated code is shown as text and never executed; review and test it before use.

## Kani Shape 1

A separate small model that writes short programs in this project's own shape language. Code on the website, not the model, turns each program into a watertight STL file in the browser. It has 19,283,712 parameters, a 1,024-token context and 19.5 MB of int8 weights. It was trained from random weights on data generated by `data/make_shapes.py`, with no pretrained weights and no third-party dataset, and it knows 166 kinds of object.

Results on the compressed weights (`kelus.shape_eval`, temperature 0): 85/89 on the final set, 71/80 on hand-written requests, 218/332 on held-out rewordings and 10/19 on declining things it cannot make. A pass means the program builds watertight, names the right kind, overlaps a reference shape and meets any size asked for within 10%.

Known limits: it often makes the wrong object when asked for something it does not know; declines can garble the name of what was asked for; a few exact bare words fail because they are reserved as test prompts; some sized requests, such as a mug with a stated height, come out broken. It makes clean toys and parts, not realistic sculpts. No STL from it has been test-printed, so check the size and the mesh before printing.

## Kani Otter 4.13

The default chat model from 2026-11-18. 306,284,544 parameters (24 layers, width 1,024), a 1,024-token context and 307 MB of int8 weights. Pretrained from random weights on 9.65B tokens (Kaggle and Daytona), then chat-tuned on Kaggle for 12,000 steps on `data/instruct-v21.jsonl`: Otter 4.12's mix with its feelings conversations cut from about half to 16.5%, plus SmolTalk, OASST1 and plain hand-written replies. No pretrained weights from anyone else.

Against Otter 4.12 (temperature 0, held-out tests): plain facts 11/24 (6/24), plain replies to "too emotional" style messages 10/12 (8/12), follow-ups kept on topic 17/18 (15/18), searches when needed 297/298 (293/298). Worse: exact place-lookup calls 255/400 (314/400), place lookups with the right location 370/400 (394/400), places looked up when not needed 8/459 (0/459), answers grounded in the given text 217/293 (248/293), crisis messages answered with help by the model itself 10/16 (12/16; the site's crisis filter still catches 16/16). It still answers some neutral questions with sympathy, and makes factual mistakes. Zero-shot base average on six standard tests: 45.1 for its base (Otter 4.12's base 41.6).

## Kani Shape 2

Kani Shape 1 continued (same 19,283,712 parameters, context raised to 2,048 tokens, 19.5 MB int8) to write painted shape programs: `mat` and `use` lines give each part a colour and a finish, and the website builds them into a GLB with PBR materials for games (or an STL for printing). Trained on Kaggle (one T4, 20,000 steps) on `data/shapes2-v1.jsonl`: 40 detailed game kinds (cartoon planes, cars, helicopters, trains, chests, barrels, crates, swords, shields, potions, slimes, food, buildings, animals...) and the 154 other Shape 1 kinds, painted. Every training program was built by the real mesher first (`data/check_shapes2.mjs`). No third-party dataset or pretrained weights.

Results (`kelus.shape2_eval`, temperature 0): 37/43 hand-written requests and 203/300 held-out wordings pass (builds watertight, right kind, asked colour used); 39/40 and 271/300 build. Known failures: no donut, a gold coin comes out as a star, a chess queen as a blob, "triple scoop" gives one scoop, an asked colour is sometimes ignored (cyan crystal came out red), short bare requests such as "make a gear" can give the wrong object, and declines can garble the name of what was asked for. Programs are read as numbers and words, never run as code. On Shape 1's own test (`kelus.shape_eval`) it does worse than Shape 1: final 73/89 (Shape 1 85/89), hand-written 63/80 (71/80), held-out 188/332 (218/332), declines 7/19 (10/19); it builds slightly more held-out programs (296/332 vs 292/332). It replaced Shape 1 as the website's 3D helper on 2026-11-18 at the user's request; Shape 1 stays selectable.

## Cide 5.1

The coding model from 2026-11-20 (experimental). 306,284,544 parameters (24 layers, width 1,024), a 4,096-token context and 307 MB of int8 weights. Cide 5 started from Kani Otter 4.13's pretrained base (9.65B tokens, before chat tuning) and learned every coding skill in one Kaggle run (20,000 steps on `data/cide-v19.jsonl`: Python, 19 languages, CRUD contracts, Kel, websites, site kinds, React, terminal commands). Cide 5 built complete pages but ignored the feature asked for (a stopwatch request got a contact form), so Cide 5.1 continued it for 6,500 steps on `data/cide-v20.jsonl`: feature websites and big planned pages plus 20% of every Cide 5 part. No pretrained weights from anyone else.

Against Cide 4.5 (temperature 0, held-out tests, static checks; generated code is not run): working websites at 4,000 tokens 8/8 (6/8; int8 copy also 8/8), big pages 5/8 (5/8), plain asks 27/28 (27/28), code quality 88/120 (89/120: Python 53/60, JavaScript 23/30, HTML 12/30), right language across 19 languages 121/152 (121/152), CRUD contracts 22/24 (18/24), basic 9/9 (9/9), website kinds 17/34 (0/34; Cide 5 15/34). Worse: follow-up edits 15/24 (16/24), development tasks 0/5 (2/5): it wrote the right queries against the wrong table names. Kel (`.lus`) programs that compile are often logically wrong. It is slower to load than Cide 4.5 (307 MB vs 206 MB) and needs about 768 MB of GPU memory for its 4,096-token cache.

## Kani Pixels v4

The website's picture maker from 2026-11-28 (experimental, kani.kelus.org/images). A 90,798,467-parameter U-Net draws 64 × 64 pictures from a written prompt; the first 16 blocks of Kani Otter 4.13 (frozen, the site's own int8 copy) read the prompt and the U-Net looks at those states through cross-attention after every attention block. The drawing layers started from Kani Pixels v3 (trained on an anime-face dataset); the caption layers are new. Trained for 199,497 steps on about 25.5M picture views (one H100 on Modal, then two T4s on Kaggle) of COCO, DOCCI, PD12M, Megalith-10m and Open Images pictures with their captions. Weights ship as 173 MiB of float16 (`kelus/export_pixels_v4.py`); the browser samples 32 Heun steps with guidance 3 on WebGPU, about 16 s a picture on an M-series Mac.

Held-out loss with the right caption is 1.2% lower than with another picture's caption (4.2% at high noise). Streets, landscapes, sky, water and colors follow the prompt; animals, people, faces, food and text usually come out as smudges. The ONNX export matched the JAX training graph within 0.07%, and the int8 Otter states gave near-identical pictures to float32 ones. The site refuses sexual, gory and similar prompts before drawing.

## Kani Pixels Upscalers 1

Since 2026-11-29 the website and the Android app (0.5.15) make Kani Pixels v4 pictures at 1920 × 1080. Pixels v4 draws a 112 × 64 picture (the same U-Net works at 16:9); sr1, a 26,375,683-parameter diffusion U-Net, enlarges it 4× to 448 × 256 in 20 Heun steps; sr2, a 1,554,499-parameter residual network (EDSR-style), enlarges that 4× to 1792 × 1024 in four overlapping tiles; a canvas scales and crops the result to 1920 × 1080. Both were trained from scratch for 10.3 hours on two Kaggle T4s on COCO 2017 train2017 photos (sr1 saw about 290k crops, sr2 about 3.6M; COCO val2017 held out). sr2 used a small adversarial loss for its last 2.8 hours.

On held-out COCO pictures sr2 scores 24.37 dB PSNR against 23.16 dB for bicubic. sr1's samples score 22.46 dB against 23.63 dB for bicubic: it invents plausible texture (grass, waves, edges) rather than the true detail, which PSNR penalizes. The upscalers cannot add what the 112 × 64 drawing lacks, so subjects stay as rough as Pixels v4 draws them, and some areas look painterly. The ONNX exports (float16 weights, `kelus/export_pixels_sr.py`) match PyTorch within 0.2%; a picture takes about 47 s on an M-series Mac's GPU. sr1's 6-channel first convolution is exported with two zero channels because onnxruntime-web's WebGPU Conv gave wrong results for 6 input channels.

## Credits for later releases

Kani Otter 4.12 was trained in part on SODA by Hyunwoo Kim et al. (2023), https://huggingface.co/datasets/allenai/soda, licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. The dialogues were filtered and reformatted for training.

Kani Otter 4.13 was pretrained from random weights on FineWeb-Edu by Hugging Face (https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and SmolLM-Corpus by Hugging Face (https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), both under the Open Data Commons Attribution License (https://opendatacommons.org/licenses/by/1-0/), and on codeparrot/github-code-clean (https://huggingface.co/datasets/codeparrot/github-code-clean), whose files keep their original repositories' licenses. Its chat tuning used SmolTalk by Hugging Face (https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) and OASST1 by OpenAssistant and its contributors (https://huggingface.co/datasets/OpenAssistant/oasst1), both licensed under Apache-2.0, plus Otter 4.12's data, including SODA (CC BY 4.0). The rows were filtered and reformatted for training.

Cide 4.5 was trained in part on the StarCoder2 Self-Alignment Dataset by BigCode (https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) and OpenCoder's algorithmic corpus (https://huggingface.co/datasets/OpenCoder-LLM/opc-annealing-corpus), both under the Open Data Commons Attribution License (https://opendatacommons.org/licenses/by/1-0/), and on Magicoder OSS-Instruct (https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K, MIT) and Magicoder Evol-Instruct (https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K, Apache-2.0). The rows were filtered and reformatted for training.

Cide 5.1 starts from Kani Otter 4.13's pretrained base (credited above) and was trained on the same coding datasets as Cide 4.5. Its terminal commands were adapted from tldr-pages (https://github.com/tldr-pages/tldr, commit 7a4d3dfb0afb8b74cb1307ae5063363ef5a1641d) and Microsoft's PowerShell-Docs (https://github.com/MicrosoftDocs/PowerShell-Docs, commit ebaa235784a688ec72ab642186c4c17460fb438b), both under the Creative Commons Attribution 4.0 International license (https://creativecommons.org/licenses/by/4.0/); PowerShell-Docs code samples are under the MIT License. The pages were filtered, reformatted and in part rewritten for training.

Kani Pixels v4 was trained on pictures and captions from COCO 2017 (https://cocodataset.org/; captions CC BY 4.0, photos under their Flickr licenses), DOCCI by Google (https://google.github.io/docci/, CC BY 4.0), PD12M by Spawning (https://huggingface.co/datasets/Spawning/PD12M; public-domain pictures, captions CDLA-Permissive-2.0), Megalith-10m (https://huggingface.co/datasets/madebyollin/megalith-10m; CC0 and public-domain Flickr photos, link list MIT, captions from aipicasso/megalith-10m-florence2, MIT) and Open Images (https://storage.googleapis.com/openimages/web/index.html; pictures CC BY 2.0). Pictures were resized and filtered for training. Its prompt reader is Kani Otter 4.13 (credited above).

## Kani Multilingual 8 pilot

Optional experimental release, continued from Otter 4.12; Otter 4.13 is now the default. Loss improved across eight languages, but generated replies still repeat and give incorrect answers. Fluency is unverified. See [pilot model card](site/models/multilingual-8-v1/MODEL_CARD.md) for limitations, sources and evaluation.
