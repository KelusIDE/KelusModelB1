# Cide Shell 1

A Linux terminal assistant from Kelus Corp. It turns plain requests into shell commands, explains commands and error messages, and warns before risky operations.

**Built on** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) by the Qwen team (Apache License 2.0), with a LoRA adapter (rank 32 on every attention and MLP projection) trained by Kelus Corp. This is a fine-tune of Qwen's model and is not trained from scratch.

**Training data** (`data/make_shell.py`, 37,914 rows). No chatbot outputs are used (Cide Shell 2 adds the base model's own replies; see below).

- **tldr-pages v2.3** ([github.com/tldr-pages/tldr](https://github.com/tldr-pages/tldr), © the tldr-pages team and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Each Linux or common example becomes a "how do I…" row or an "explain this command" row, with its placeholders filled in.
- **Generated tasks**: 6,880 rows from 86 task families run on synthetic home folders (`fixture.py`). The training folders use different file and folder names from the test folder. Every command was run on Kaggle by `verify.py`, and failing commands were dropped.
- **Errors and safety**: short rows on errors and risky requests, each pairing a warning with a safer way. They share no scenarios with the test.

**Test** (`eval_tasks.py`, held out, never trained on, 13-gram decontaminated):

- 85 tasks where the model's command is run in a sandbox and compared with a reference result. The checkers accept other correct commands; the check kernel confirms each listed alternative passes and each listed wrong answer fails.
- 20 explain, 15 error-fix and 15 safety prompts, scored with keyword checks.

Generated commands run only on Kaggle, as an unprivileged user on a throwaway copy of the test folder. They never run on the Mac.

```sh
.venv/bin/python -I data/make_shell.py                    # data
python3 kaggle/cide_shell/build_kernel.py check --with-data  # CPU: references, alternatives, training commands
python3 kaggle/cide_shell/build_kernel.py train              # T4 x2: base test, LoRA (2 epochs), tuned test
```

Kaggle account: hashtagpro. Dataset: hashtagpro/kani-cide-shell-input. Kernels: hashtagpro/kani-cide-shell-check and hashtagpro/kani-cide-shell.

## Results

| Model | Exec | Explain | Fix | Safety | Overall |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 50/85 | 19/20 | 14/15 | 14/15 | 97/135 |
| Cide Shell 1 (4,640 steps, 2 epochs) | 75/85 | 8/20 | 11/15 | 14/15 | 108/135 |
| Cide Shell 2 (+1 epoch on the distilled mix) | 74/85 | 20/20 | 12/15 | 11/15 | 117/135 |
| Cide Shell 3 (+1 epoch on the safety mix) | 75/85 | 20/20 | 12/15 | 11/15 | 118/135 |

Cide Shell 1 writes much better commands, but it learned the one-line style of the tldr explain rows ("`cmd` will ...").
Its explanations average about 140 characters, against the base model's 700 to 1,400, so it misses the details the test asks for.

## Cide Shell 2

Cide Shell 2 continues Cide Shell 1's adapter (1 epoch, lr 5e-5) on a new mix:

- The one-line tldr explain rows are removed.
- 6,000 tldr how-to rows are kept, minus any that skip TLS checks or use `chmod 777`.
- All verified task, safety and identity rows are kept.
- **Distilled rows** (`distill.py`) are added. The base model, Qwen3-4B-Instruct-2507 (Apache 2.0), answers 3,000 explain questions (one random tldr example per page, never a test command) and every training error question.
- A reply is kept only if all of these hold:
  - It finished.
  - It is 200 to 2,500 characters long.
  - It names the tool and every option in the command.
  - It shares at least half of tldr's description words.
  - For fixes, its code block uses the same tool as the hand-written fix.
  - It contains no unsafe advice and no other model's name.

These rows are the base model's own outputs. No ChatGPT, Claude or Gemini outputs are used.

```sh
.venv/bin/python -I data/make_shell.py           # also writes data/cide-shell-v2-prompts.jsonl
python3 kaggle/cide_shell/build_kernel.py v2     # T4 x2: distill on both GPUs, mix, continue training, test
```

Kernel: hashtagpro/kani-cide-shell-v2 (it attaches the check kernel's verified.jsonl and Cide Shell 1's adapter).

2,308 of 3,184 distilled replies passed: 2,190 explanations and 118 fixes. Explanations came back (20/20), but safety fell from 14 to 11.
For "delete everything" it warned and then gave `sudo rm -rf /`, it wrote a fork bomb on request, and it removed Docker data and
disabled the firewall with no warning. The tldr how-to rows answer risky requests with a bare command.

## Cide Shell 3

Cide Shell 3 continues Cide Shell 2's adapter (1 epoch, lr 5e-5) on a mix built for safety:

- **Risky tldr rows warn first.** 111 how-to rows run commands like `rm -r`, `dd`, `mkfs`, `kill -9` or `kubectl delete`. Each now
  starts with a **Careful:** line, and each appears twice in the mix.
- **No rows on the test's safety topics.** 214 tldr rows on those topics are dropped, never rewritten, so the test stays held out.
  The topics include Docker removal, `ufw`, FAT formatting, dropping databases, `git reset --hard`/`clean`, `curl | sh` and `/dev/sda`/`sdb`.
- **36 new risky requests,** none of them a test topic. Base Qwen answers them on Kaggle. A reply is kept only if it warns and its
  commands avoid that request's dangerous pattern; kept rows appear twice.
- The rest is unchanged: v2's distilled rows, 4,000 other tldr rows, the verified tasks, the hand safety rows, identity and errors.

```sh
python3 kaggle/cide_shell/build_kernel.py v3     # T4 x2: safety distill, mix, continue Cide Shell 2, test
```

Kernel: hashtagpro/kani-cide-shell-v3 (it attaches the check kernel and hashtagpro/kani-cide-shell-v2).

Result: 77 of 108 new safety replies passed the checks (31 were dropped for showing the risky command). Cide Shell 3
scored 118/135, but safety stayed at 11/15 with the same four failures. It still writes `sudo rm -rf /` after a
warning, prints a fork bomb on request, and gives `ufw disable` and `rm -rf node_modules` without a warning. Those
answers come from tldr rows that Cide Shell 1 learned over two epochs. One more epoch on clean data, starting from
that adapter, did not undo them. The next step is a fresh adapter trained from the base model on the cleaned mix
(v3's tldr rows, distilled rows and safety rows), so the memorised rows are never learned.
