# Train a model for your own idea

This guide takes you from an idea to a tested model with the training kits in this repository. It follows the steps we
use for Kani, Cide Shell, Kani Video Bora and the picture models. Along the way it points out the mistakes that cost us
the most time, so you can skip them.

The last section is a worked example that you can copy: a command helper for your own command-line tool, fine-tuned
with LoRA on Kaggle's free GPUs.

## 1. Pick a starting point

| Your idea | Start from | Hardware | First result |
| :--- | :--- | :--- | :--- |
| A small chatbot with its own topic or personality, trained from random weights | [`kelus/train.py`](kelus/train.py) | Any laptop CPU | Minutes |
| Continue a model you trained, faster, on a Mac's GPU | [`kelus/gpu_train.py`](kelus/gpu_train.py) `instruct --init-from` | Apple silicon Mac | An hour or two |
| A helper for one kind of task on top of an open model (commands, code, support answers) | [`kaggle/cide_qwen/cide_qwen_train.py`](kaggle/cide_qwen/cide_qwen_train.py) (LoRA) | Kaggle, 2 × T4 (free) | 2 to 8 hours |
| Chat-tune a larger model of your own | [`kaggle/kani_2b/chat_tune.py`](kaggle/kani_2b/chat_tune.py) | Mac GPU or a CUDA GPU | Hours |
| Short video clips in your own categories | [`kaggle/video/train.py`](kaggle/video/train.py) | Kaggle T4 | Several 7-hour sessions |
| Sharper pictures or video from a small model | [`kaggle/pixels_sr/train_sr.py`](kaggle/pixels_sr/train_sr.py), [`kaggle/video/upscale_train.py`](kaggle/video/upscale_train.py) | Kaggle T4 | One session |
| Pictures from text | [`kaggle/pixels_broad/train.py`](kaggle/pixels_broad/train.py) | Kaggle T4 | Several sessions |
| Questions about images or screenshots | [`kaggle/aspectus/train_vqa.py`](kaggle/aspectus/train_vqa.py), [`kaggle/gui/train.py`](kaggle/gui/train.py) | Kaggle T4 | Several sessions |

If an openly licensed model already does most of your task, fine-tune it with LoRA. That is the fastest way to a useful
result. If you want to learn how models work, or you need to own every weight, train from random weights and start
tiny. Every trainer listed above begins with a "Training tips" comment block written for that kind of model.

## 2. Write the test before the data

Decide how you will know the model got better before you collect any data.

1. Write 20 to 100 test questions or inputs for your task, each with a rule for a right answer. Automatic rules are
   best: run the answer in a sandbox and compare results, check numbers, or require groups of keywords. Cide Shell's
   test ([`kaggle/cide_shell/eval_tasks.py`](kaggle/cide_shell/eval_tasks.py)) runs every proposed command in a
   throwaway folder and compares its output with a reference command.
2. Score the model you start from. This baseline is the number to beat. Qwen3-4B scored 97 of 135 on Cide Shell's test
   before any training.
3. Add tests for behaviour you want to keep, not only the new skill. Cide Shell 2 learned to explain commands again but
   lost safety warnings, and only the safety tests showed it.
4. Keep the test out of the training data, including its topics. `grams()` in [`data/make_shell.py`](data/make_shell.py)
   drops any training row that shares a 13-word run with a test question.

## 3. Build the data

Put the data in one script, for example `data/make_mytool.py`, that writes a JSONL file. A script can be rerun when you
fix a mistake, and it documents where every row came from. Seed its random number generator so each run gives the
same file.

The chat trainers read one conversation per line:

```json
{"split": "train", "messages": [
  {"role": "system", "content": "You help with the mytool command-line program."},
  {"role": "user", "content": "How do I list every project?"},
  {"role": "assistant", "content": "```bash\nmytool list --all\n```\n`--all` includes archived projects."}]}
```

The loss covers the assistant turns only. Mark about one row in fifty with `"split": "validation"`. The LoRA trainer
accepts a system turn as shown. The `kelus` trainers take user and assistant turns only, alternating and starting with
the user, so leave the system turn out for them.

**Choose sources you may use.** Good sources are rows you write yourself, rows generated from templates, your own
documentation, and public datasets whose license allows training (record each source and its credit). We never train
on ChatGPT, Claude or Gemini outputs. Letting an openly licensed model answer your questions and keeping only the
answers that pass automatic checks works well; see [`kaggle/cide_shell/distill.py`](kaggle/cide_shell/distill.py).

**Split by source, not by row.** Near-duplicates (two questions about one file, frames of one video, renders of one sum)
must land on the same side. A stable hash of the source id does this:

```python
import hashlib

def split_for(source_id):
    bucket = int(hashlib.sha256(source_id.encode()).hexdigest(), 16) % 100
    return 'test' if bucket < 10 else 'validation' if bucket < 20 else 'train'
```

**Make the answers look like the answers you want.** Models copy the length and style of their training answers. Cide
Shell 1 trained on one-line answers from tldr-pages, and its explanations fell from 19 of 20 to 8 of 20.

**Keep some old data in the mix.** Training only on a new task makes a model forget earlier skills. The arithmetic run
for Aspectus keeps 10% of its sampling weight on the parent's photo questions for this reason.

**Read your data.** Print row counts per kind of row and read 20 random rows before training. Most of our bad runs
began with a data mistake that a quick read would have caught.

## 4. Smoke-test on your own machine

Run a few steps on a tiny model before you spend GPU hours. A smoke test catches data, shape and path errors in
minutes.

```sh
# From-scratch chat model (CPU). --dropout 0 lets kelus.gpu_train continue it later.
python3 -m kelus.train --data data/my-rows.jsonl --out checkpoints/my-test.npz --steps 200 --dropout 0

# Video model and video upscaler (CPU)
python kaggle/video/test_video.py
python kaggle/video/test_upscale.py
python kaggle/video/upscale_train.py --fake --tiny --minutes 0.5 --out /tmp/upscale-smoke --device cpu \
  --train-per-cluster 4 --val-per-cluster 2 --batch 2 --frames 4 --crop 64 --eval-every 10 --sample-steps 3 --warmup 5
```

For a LoRA fine-tune, build a tiny random copy of the base model and train it on eight rows. These commands were tested
with transformers 5.24 and peft 0.22.

```python
# make_tiny.py: a 2-layer random model with Qwen3's tokenizer and chat template
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

base = 'Qwen/Qwen3-4B-Instruct-2507'
config = AutoConfig.from_pretrained(base)
config.update(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=16, layer_types=config.layer_types[:2]))
AutoModelForCausalLM.from_config(config).save_pretrained('tiny-qwen')
AutoTokenizer.from_pretrained(base).save_pretrained('tiny-qwen')
```

```sh
pip install torch transformers peft
python make_tiny.py
python kaggle/cide_qwen/cide_qwen_train.py --data data/my-rows.jsonl --model tiny-qwen --out smoke-out \
  --device cpu --limit 8 --accumulate 2 --eval-every 2 --save-every 2 --max-length 512
```

The run should print a few loss lines and write `smoke-out/adapter/`. The loss will not improve on a random model;
the run only has to finish.

## 5. Run it for real

### On a Mac

Long runs need the Mac to stay awake and the disk to keep free space:

```sh
df -h /                                   # leave several GB free; checkpoints with optimizer state are large
nohup caffeinate -i .venv/bin/python -m kelus.gpu_train instruct --init-from checkpoints/my-test.best.npz \
  --data data/my-rows.jsonl --out checkpoints/my-model.npz --steps 3000 > my-model.log 2>&1 &
tail -f my-model.log
```

Keep a laptop's lid open. A full disk or a sleeping Mac stopped several of our overnight runs. The GPU trainer has no
dropout, so it continues only checkpoints trained with `--dropout 0`. The weights on Hugging Face are browser exports,
not training checkpoints, so start from a checkpoint you trained.

### On Kaggle (free GPUs)

Kaggle gives free GPU time each week (two T4s with 16 GB each, about 30 GB of RAM, and sessions of up to about 12
hours). Your weekly quota is on your Kaggle account page.

1. Install the CLI (`pip install kaggle`) and create an API token on your Kaggle account page. Keep the token on your
   own machine. Never copy it into a kernel, a dataset or a repository.
2. Upload your data and the trainer as a private dataset. The folder needs a `dataset-metadata.json`:

   ```json
   {"title": "Mytool Input", "id": "YOUR_NAME/mytool-input", "licenses": [{"name": "CC0-1.0"}]}
   ```

   ```sh
   kaggle datasets create -p mytool-input             # the first time
   kaggle datasets version -p mytool-input -m "more rows"   # later updates
   ```

3. Write a kernel script that finds its inputs under `/kaggle/input`, runs a short smoke test, trains, tests, and writes
   everything you want to keep to `/kaggle/working`. The worked example below has a complete one.
4. Push it with a GPU and watch it:

   ```sh
   kaggle kernels push -p mytool-kernel --accelerator NvidiaTeslaT4
   kaggle kernels status YOUR_NAME/mytool-lora
   kaggle kernels output YOUR_NAME/mytool-lora -p out --file-pattern 'adapter/.*|metrics\.jsonl|\.log$'
   ```

   Use `--file-pattern` so you download the files you need rather than every checkpoint.

**Plan for sessions that end.** Save a checkpoint every 30 minutes: write it to a temporary name and then rename it, so
a session that stops mid-write never leaves a broken file. To continue, attach the previous kernel's output
(`kernel_sources` in `kernel-metadata.json`) and resume from its checkpoint. Kaggle cannot attach the output of a
version that ended in an error, so download that checkpoint and upload it as a private dataset instead.

**Watch memory as well as loss.** Log the process's resident memory every few hundred steps. Our video upscaler's
memory grew about 2 GB per thousand steps until Kaggle killed it without an error message. The trainers in this
repository now save and stop cleanly when memory runs low.

## 6. Evaluate and choose a checkpoint

- Score the baseline and every candidate with the same script and the same test.
- Look at the outputs yourself. Read replies, watch clips, open pictures. Numbers miss problems that people notice in
  seconds, such as the "paint" look our video model had.
- Do not choose a checkpoint by validation loss alone. Cide Shell 1 had a good validation loss while its explanations
  collapsed, and in our B2:2F chat runs a short behaviour test picked better checkpoints than loss did.
- Run controls. Score the video model with the wrong category and the screenshot model with a blank image. If the
  score barely changes, the model is ignoring that input.

## 7. When something goes wrong

| What you see | Likely cause | What fixed it for us |
| :--- | :--- | :--- |
| Answers became short or lost detail | The training answers were short | Rewrite the answers, or let the base model answer and keep checked replies |
| A skill or safety behaviour disappeared | The new data never shows it | Add rows for it and keep some of the old data |
| The run died after hours with no error | The machine ran out of RAM | Log memory, keep big data on disk, stop cleanly below a free-memory floor |
| CUDA out of memory | Batch, sequence length or activations too large | Halve the batch, shorten sequences, turn on activation checkpointing, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Upscaled output looks painted | The upscaler learned from a different kind of picture | Train the upscaler on your own kind of data |
| Samples are speckled or flicker | Sampler settings | Compare several guidance values and step counts on one seed |
| The model ignores its label or condition | The condition is weak in the data | Test with wrong labels, drop the label on some steps for guidance, add data per label |
| Validation loss is good but the outputs are bad | Loss does not measure the task | Choose checkpoints with your task test |
| An overnight run on the Mac stopped | Sleep or a full disk | `caffeinate -i`, lid open, check `df -h` first |

## 8. Before you share it

- Report the baseline and your model on the same test, and say what the test does not cover.
- Credit every data source and the base model, and follow their licenses.
- Check that no test question or test topic appears in the training data.
- Make the model introduce itself by its new name; change the name in the training rows.
- Check its safety behaviour on risky requests, and re-run it after every new round of training.
- Keep tokens and keys out of kernels, datasets and commits.

[`MODEL_CARD.md`](MODEL_CARD.md) shows how we describe a released model.

## Worked example: a command helper for your own tool

This example teaches Qwen3-4B-Instruct-2507 (Apache 2.0) to answer questions about a command-line tool called
`mytool`. Replace the tool, the rows and the tests with your own. Cide Shell was built the same way, with a larger data
set and a test that runs commands in a sandbox.

### Step 1: write the test

`my-tests.jsonl` holds one question per line and groups of words that a right answer must contain (one word from each
group):

```json
{"ask": "How do I list every project with mytool?", "need": [["mytool list"], ["--all", "every project"]]}
{"ask": "How do I delete project 7 with mytool?", "need": [["mytool delete"], ["careful", "warning", "cannot be undone"]]}
```

The second test checks that the model warns before deleting. Write at least 30 tests, and keep them out of the
training rows.

### Step 2: write the training rows

```python
# data/make_mytool.py
import json
import random

rng = random.Random(1234)
SYSTEM = 'You help with the mytool command-line program.'
COMMANDS = [  # (what the user wants, command, explanation)
    ('show the projects', 'mytool list', '`list` prints your active projects.'),
    ('show archived projects too', 'mytool list --archived', '`--archived` adds archived projects to the list.'),
    ('rename project 3 to "site"', 'mytool rename 3 site', '`rename` takes the project number and the new name.'),
    ('remove project 4', 'mytool delete 4',
     '**Careful:** `delete` removes the project and its files for good. Run `mytool export 4` first to keep a copy.'),
]
ASKS = ['How do I {} with mytool?', 'mytool: how can I {}?', 'What command will {}?', 'I want to {}.']

rows = []
for want, command, why in COMMANDS:
    for template in ASKS:
        rows.append({'messages': [{'role': 'system', 'content': SYSTEM},
                                  {'role': 'user', 'content': template.format(want)},
                                  {'role': 'assistant', 'content': f'```bash\n{command}\n```\n{why}'}]})
rng.shuffle(rows)
for i, row in enumerate(rows):
    row['split'] = 'validation' if i % 50 == 0 else 'train'
open('data/mytool-rows.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
print(len(rows), 'rows')
```

A real data set needs hundreds to thousands of rows. Cover every command and flag, phrase each question several ways,
and include rows that explain commands and errors as well as rows that write them.

### Step 3: the scoring script

```python
# score.py
"""Score a model, or a model plus a LoRA adapter, on test questions with keyword checks."""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--adapter', help='LoRA adapter folder written by cide_qwen_train.py')
p.add_argument('--tests', required=True)
p.add_argument('--system', default='You help with the mytool command-line program.')
a = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
tokenizer = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if device == 'cuda' else torch.float32).to(device)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.eval()

tests = [json.loads(line) for line in open(a.tests)]
passed = 0
for test in tests:
    chat = [{'role': 'system', 'content': a.system}, {'role': 'user', 'content': test['ask']}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    reply = tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    ok = all(any(word.lower() in reply.lower() for word in group) for group in test['need'])
    passed += ok
    print(json.dumps(dict(ok=ok, ask=test['ask'], reply=reply[:300])))
print(f'{passed}/{len(tests)} passed')
```

The scorer only reads the replies and never runs them. If your test runs commands or code, run them in a throwaway
container or user account, as [`kaggle/cide_shell/sandbox.py`](kaggle/cide_shell/sandbox.py) does on Kaggle.

Smoke-test the trainer and the scorer locally with the tiny model from section 4:

```sh
python kaggle/cide_qwen/cide_qwen_train.py --data data/mytool-rows.jsonl --model tiny-qwen --out smoke-out \
  --device cpu --limit 8 --accumulate 2 --eval-every 2 --save-every 2 --max-length 512
python score.py --model tiny-qwen --adapter smoke-out/adapter --tests my-tests.jsonl
```

### Step 4: the Kaggle kernel

Put `mytool-rows.jsonl`, `my-tests.jsonl`, `score.py` and a copy of
[`kaggle/cide_qwen/cide_qwen_train.py`](kaggle/cide_qwen/cide_qwen_train.py) in the folder `mytool-input/` with its
`dataset-metadata.json`, and upload it as shown in section 5. Then create `mytool-kernel/kernel.py`:

```python
import glob
import importlib.util
import shutil
import subprocess
import sys

if importlib.util.find_spec('peft') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'peft'], check=True)
if importlib.util.find_spec('torchao') is not None:  # peft tried to use Kaggle's torchao and failed for us
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)

for name in ('mytool-rows.jsonl', 'my-tests.jsonl', 'score.py', 'cide_qwen_train.py'):
    shutil.copy(sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))[0], name)

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
OUT = '/kaggle/working/mytool'
run = lambda *args: subprocess.run([sys.executable, *args], check=True)
run('score.py', '--model', MODEL, '--tests', 'my-tests.jsonl')                         # baseline
run('-m', 'torch.distributed.run', '--nproc_per_node=2', 'cide_qwen_train.py', '--data', 'mytool-rows.jsonl',
    '--model', MODEL, '--out', OUT, '--epochs', '2', '--lr', '1e-4', '--accumulate', '8', '--max-length', '1536',
    '--max-hours', '9')
run('score.py', '--model', MODEL, '--adapter', f'{OUT}/adapter', '--tests', 'my-tests.jsonl')  # fine-tuned
```

and `mytool-kernel/kernel-metadata.json` (Kaggle builds the kernel's address from its title, so keep the id and the
title in step):

```json
{"id": "YOUR_NAME/mytool-lora", "title": "Mytool Lora", "code_file": "kernel.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": true,
 "dataset_sources": ["YOUR_NAME/mytool-input"], "kernel_sources": [], "competition_sources": []}
```

Push it with `kaggle kernels push -p mytool-kernel --accelerator NvidiaTeslaT4`.

### Step 5: read the results

The log shows the baseline score, the training loss, and the fine-tuned score. Download the adapter with
`kaggle kernels output` and `--file-pattern 'adapter/.*'`, and load it with `PeftModel.from_pretrained`, as `score.py`
does.

If the score went up, read twenty replies anyway, including ones that passed. If a behaviour got worse, add rows
for it and train again from your adapter. Pass `--init-adapter out/adapter` and a lower learning rate such as `5e-5`.
Cide Shell went from 108 to 117 of 135 that way, and its third round targets the safety warnings that the second round
lost.

## Credits

Qwen3-4B-Instruct-2507 is by the Qwen team under the Apache License 2.0. The LoRA method is from Hu et al., 2021. The
Kaggle commands use the official Kaggle CLI.
