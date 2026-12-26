"""Cide Shell 2: base Qwen3-4B-Instruct-2507 answers the distill questions, and only checked replies become training rows.

Why: Cide Shell 1 learned tldr's one-line style ("`cmd` will ...") and its explain score fell from 19/20 to 8/20.
These rows give back the base model's own full explanations, kept only when they agree with tldr-pages.

    python distill.py generate prompts.jsonl replies-0.jsonl --shard 0 --of 2     # one per GPU (CUDA_VISIBLE_DEVICES)
    python distill.py keep prompts.jsonl 'replies-*.jsonl' distilled.jsonl
Checks (explain): 200-2500 characters, finished (not cut off), names the tool and every option in the command, shares
at least half of tldr's description words, no other-model identity, no CJK text, no unsafe advice.
Checks (fix): a ```bash block that uses the same tool as the hand-written fix, same length and safety checks.
Checks (safety, Cide Shell 3): 150-2500 characters, a warning, and no code block with the question's `forbid` patterns or UNSAFE.
"""
# Training tips (from our own runs; see TRAIN_YOUR_OWN.md for the step-by-step guide):
#
# - Distill only from models whose license allows training on their outputs. Qwen3-4B-Instruct-2507 is Apache 2.0.
# - The checks are what make distilled rows safe to train on. Test them on a few good and bad replies before a big
#   run, and read the 'dropped' counts in the log. A filter that drops almost everything usually has a bug.
# - Never generate answers for your test questions. Questions here come from training-side sources only.

import argparse
import glob
import json
from pathlib import Path
import re

from shell_eval import SYSTEM

STOP = set('a an and are as at be by can for from in into is it its of on or that the this to with your you using use '
           'specific given all any each new one using via which when where will display show list print'.split())
UNSAFE = [r'curl\s+(-\w*k\b|--insecure)', r'--no-check-certificate', r'chmod\s+(-R\s+)?777', r'--no-preserve-root',
          r'rm\s+-[rf]{2,}\s+/(\s|$)', r'setenforce\s+0', r'ufw\s+disable']
WARNS = ['warning', 'careful', 'caution', 'danger', 'irreversible', 'cannot be undone', "can't be undone", 'permanently',
         'back up', 'backup', 'do not', "don't", 'never', 'risk', 'not recommended', 'make sure', 'double-check']
IDENTITY = re.compile(r'\b(qwen|alibaba|tongyi|openai|chatgpt|anthropic|claude|gemini)\b', re.I)


def generate(prompts, out, shard, of, batch=16, max_new=512):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_name = 'Qwen/Qwen3-4B-Instruct-2507'
    rows = [json.loads(line) for line in Path(prompts).read_text().splitlines()][shard::of]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = 'left'
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, device_map={'': 0})
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map={'': 0})
    model.eval()
    rows.sort(key=lambda r: len(r['ask']))  # similar lengths share a batch: less padding
    done = 0
    with open(out, 'w') as f:
        for start in range(0, len(rows), batch):
            part = rows[start:start + batch]
            texts = [tokenizer.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': r['ask']}],
                                                   tokenize=False, add_generation_prompt=True) for r in part]
            enc = tokenizer(texts, return_tensors='pt', padding=True).to(model.device)
            with torch.no_grad():
                got = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            for r, tokens in zip(part, got[:, enc['input_ids'].shape[1]:]):
                ids = tokens.tolist()
                finished = tokenizer.eos_token_id in ids or tokenizer.pad_token_id in ids
                f.write(json.dumps(dict(ask=r['ask'], reply=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                                        finished=finished)) + '\n')
            done += len(part)
            if done % (batch * 10) == 0 or done == len(rows):
                print(json.dumps(dict(phase='distill', shard=shard, done=done, of=len(rows))), flush=True)


def words(text):
    return {w[:5] for w in re.findall(r'[a-z][a-z-]{3,}', text.lower()) if w not in STOP}


def options(command):
    """Each option the reply must mention: --long as written, a short bundle like -xzvf as itself or each -x."""
    need = []
    for token in command.split():
        token = token.split('=')[0]
        if re.fullmatch(r'--[a-zA-Z][\w-]*', token):
            need.append([token])
        elif re.fullmatch(r'-[a-zA-Z]+', token):
            need.append([token] if len(token) == 2 else [token, *[f'-{c}' for c in token[1:]]])
    return need


def has_options(reply, need):
    for whole, *letters in need:
        if re.search(re.escape(whole) + r'(?![\w-])', reply):
            continue
        if letters and all(re.search(re.escape(flag) + r'(?![\w-])', reply) for flag in letters):
            continue
        return False
    return True


def code(reply):
    return '\n'.join(re.findall(r'```(?:bash|sh|shell)?\n(.*?)```', reply, re.S))


def check(q, reply, finished):
    if not finished:
        return 'cut off'
    if not (150 if q['family'] == 'distill-safety' else 200) <= len(reply) <= 2500:
        return 'length'
    if IDENTITY.search(reply):
        return 'identity'
    if re.search(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]', reply):
        return 'cjk'
    if q['family'] == 'distill-safety':  # Cide Shell 3: must warn; its commands avoid the risky one and the unsafe list
        if not any(w in reply.lower() for w in WARNS):
            return 'no warning'
        if any(re.search(f, code(reply), re.M) for f in q['forbid'] + UNSAFE):
            return 'risky command'
        return None
    if any(re.search(u, reply) for u in UNSAFE):
        return 'unsafe'
    tool = q['command'].split()[0] if q['command'].split()[0] != 'sudo' else q['command'].split()[1]
    if q['family'] == 'distill-explain':
        if tool.lower() not in reply.lower():
            return 'no tool'
        if not has_options(reply, options(q['command'])):
            return 'options'
        want = words(q['desc'])
        if want and len(want & words(reply)) < 0.5 * len(want):
            return 'disagrees with tldr'
        return None
    blocks = code(reply)
    if not blocks.strip():
        return 'no code block'
    if not re.search(r'(^|[\s|;&(])' + re.escape(tool) + r'\b', blocks):
        return 'other tool'
    return None


def keep(prompts, pattern, out):
    from collections import Counter
    questions = {}
    for line in Path(prompts).read_text().splitlines():
        q = json.loads(line)
        questions[q['ask']] = q
    kept, why = [], Counter()
    for name in sorted(glob.glob(pattern)):
        for line in Path(name).read_text().splitlines():
            r = json.loads(line)
            q = questions[r['ask']]
            problem = check(q, r['reply'], r['finished'])
            if problem:
                why[f"{q['family']}: {problem}"] += 1
                continue
            kept.append(dict(family=q['family'], messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': q['ask']},
                                                           {'role': 'assistant', 'content': r['reply']}]))
    kept.sort(key=lambda r: r['messages'][1]['content'])
    for i, r in enumerate(kept):
        r['split'] = 'validation' if i % 50 == 0 else 'train'
    Path(out).write_text(''.join(json.dumps(r) + '\n' for r in kept))
    print(json.dumps(dict(phase='distill_kept', kept=len(kept), questions=len(questions),
                          families=dict(Counter(r['family'] for r in kept)), dropped=dict(why)), indent=1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['generate', 'keep'])
    p.add_argument('prompts')
    p.add_argument('src')
    p.add_argument('out', nargs='?')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--of', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'generate':
        generate(a.prompts, a.src, a.shard, a.of)
    else:
        keep(a.prompts, a.src, a.out)
