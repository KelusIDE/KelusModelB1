Kani eight-language pilot
========================

Languages: English, Korean, Japanese, Chinese (Simplified target; OASST2 can contain mixed scripts), Spanish, French, German, Portuguese.

This continues our own Otter 4.12 release weights with the original 4,096-token vocabulary and 1,024-token context. It does not import another model's weights or swap the tokenizer. MLX handles Mac GPU arithmetic; the existing Rust tokenizer handles text preparation.

Sources
-------

- [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), Apache-2.0, original annotations only. Revision `f9ea04583f02a8f86404ff6c58bf75fe637df8a2`.
- [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2), Apache-2.0, local November 2023 ready trees. Uses accepted rank-zero assistant replies; excludes deleted and synthetic messages.

Place Aya's `data/train-00000-of-00001.parquet` in `data/multilingual-chat-sources/aya-train.parquet`. The existing OASST archive is `data/everyday-sources/2023-11-05_oasst2_ready.trees.jsonl.gz`. The builder records both source hashes, parent hash, counts and filters in its manifest. Source language labels have not been manually audited.

Prepare with `.venv/bin/python -m data.make_multilingual_chat`. Its output directory must be new. It keeps complete conversations fitting the model context, removes duplicate conversations and code-heavy tasks, and keeps source families, normalized prompts and shared long answers in one split. `instruction.jsonl` contains only training and validation rows; `heldout.jsonl` is reserved for evaluation. Probe prompts are also excluded from training.

Run
---

`.venv/bin/python -u -m kelus.multilingual_train`

The queue waits for the active Cide 4.7 runner and other detected Kani training/evaluation modules. Only one queue for this run can acquire its lock. It checks input hashes and at least 10 GiB free space, evaluates the parent, trains a separate checkpoint for 3,000 updates (batch 2, learning rate 0.00002, 9 GiB GPU cap), then evaluates the best validation checkpoint. Each language receives the same sampling probability. All explicitly selected validation rows are scored every 250 steps. Saves retain a resumable latest checkpoint and weights-only best checkpoint. Restart the same command to resume saved training; the learning-rate schedule restarts for the remaining steps, as in the existing GPU trainer.

Status: `cat training-runs/kani-multilingual-8-v1/status.json`

Training progress: `tail -f training-runs/kani-multilingual-8-v1/train.log`

Outputs: `checkpoints/kani-multilingual-8-v1.npz`, `.best.npz`; baseline and candidate reports, generated replies and per-language held-out losses under `training-runs/kani-multilingual-8-v1/`.

Assessment
----------

The filtered training set has 27,866 conversations, including only 113 Korean conversations. Balanced sampling prevents those rows being drowned out, but cannot supply missing diversity. This pilot is not evidence of fluency in eight languages. Review the generated paragraph and arithmetic replies in every language, check relevance and factual correctness, and add fresh multi-turn tests before release. Validation loss alone cannot establish conversational ability. Parent exposure to these source datasets is not fully known, so held-out means disjoint from this run's training data. After reviewing the saved outputs, the candidate was released on 2026-11-08 as an explicitly experimental website and Android option. Otter 4.12 remains the default; the CLI is unchanged. This is a testable pilot, not a fluency claim.
