# Anime persona v2 pilot

Private run: https://www.kaggle.com/code/hashtagpro/kani-otter-anime-v2

This continues our existing Otter 4.12 weights. It trains a text persona, not an image generator. No external pretrained weights are used.

The previous anime run completed 350 steps, but its raw responses did not reliably follow the style request. Its low training loss did not establish useful behavior.

V2 uses one target per prompt, explicit style instructions, matched factual explanations, and plain-answer transitions. `data/make_anime_persona_v2.py` produces 818 training and 40 validation examples. Validation scenario families are held out. This is a small pilot, not proof of broad generalization.

Training runs on Kaggle GPU with internet disabled: at most 800 steps or 1,800 training seconds, with validation every 50 steps and early stopping after four checks without a sufficient improvement. Startup and response evaluation take additional time. The optimizer checkpoint remains available for resuming.

Inputs:

- `hashtagpro/kani-otter-4-12-anime-input`: existing parent weights and model/tokenizer implementation.
- `hashtagpro/kani-anime-v2-repair-input`: generated data, this trainer, evaluator, and settings.

`kernel.py` launches training and evaluates the parent and candidate. Inspect `behavior-probes.json`, `status.json`, and `review-required.json` in the run outputs. A completed job does not automatically approve or publish its weights. The website keeps its existing model.

Check status with `kaggle kernels status hashtagpro/kani-otter-anime-v2`. Download only reports initially:

```sh
kaggle kernels output hashtagpro/kani-otter-anime-v2 -p /private/tmp/kani-anime-v2-results --file-pattern '.*\.(json|log)$'
```

The submitted kernel metadata is saved beside the launcher. For another submission, stage only `kernel.py` and `kernel-metadata.json` into a kernel directory; stage the trainer, evaluator, settings, and generated JSONL into the repair dataset separately. Never bundle API credentials.

The site handoff from the other computer was built in `Kelus site ref/web` and published using `Kelus site ref/site-src/deploy-pages.sh`. Its Community backend configuration is in `Kelus site ref/community-worker/wrangler.jsonc`.
