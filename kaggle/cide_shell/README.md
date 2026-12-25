# Cide Shell 1

A Linux terminal assistant from Kelus Corp. It turns plain requests into shell commands, explains commands and error messages, and warns before risky operations.

**Built on** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) by the Qwen team (Apache License 2.0), with a LoRA adapter (rank 32 on every attention and MLP projection) trained by Kelus Corp. This is a fine-tune of Qwen's model and is not trained from scratch.

**Training data** (`data/make_shell.py`, 37,914 rows). No chatbot outputs are used.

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
