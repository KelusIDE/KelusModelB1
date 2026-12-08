# Anime v3: grounding and retention pilot

Run: https://www.kaggle.com/code/hashtagpro/kani-otter-anime-v3

Starts from our original mounted Otter 4.12 weights, not the repetitive v2 candidate. The v2 downloaded NPZ was deleted at the user's request; new weights stay on Kaggle.

`data/make_anime_persona_v3.py` builds 2,834 training and 664 validation examples: the previous persona exercises plus grounded short paragraphs, fact retrieval, basic addition, and arithmetic stories. Grounding validation uses unseen people; arithmetic validation uses unseen first operands. No exact prompt, answer, or scenario family overlaps across splits. Every row fits the parent tokenizer context. This synthetic curriculum is limited and does not establish broad intelligence or writing quality.

Settings: learning rate 3e-6, 800 maximum steps, batch 2 with 8 accumulation batches, validation on a fixed sample of 160 examples every 50 steps, patience 6, and a 1,800-second training limit. Startup and raw generation evaluation take additional time. The evaluator includes unseen grounding/paragraph and addition probes alongside the existing behavior probes. Inspect responses before any release.

The private input dataset is `hashtagpro/kani-anime-v3-grounding-input`; the existing parent input remains `hashtagpro/kani-otter-4-12-anime-input`. The launcher preserves remote resume checkpoints and does not deploy models or download weights to the Mac.

Check with `kaggle kernels status hashtagpro/kani-otter-anime-v3`. Use the output download command with a JSON/log filter to inspect reports without downloading NPZ or optimizer files.
