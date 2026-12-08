"""A public Hugging Face chat model (e.g. Qwen2.5-Coder-1.5B-Instruct) behind kelus.model.Model's interface, so the
Cide tests (website_eval, react_eval, lus_eval, ...) can score it unchanged: `Model.load(folder)` returns one of these
when `folder` holds a Hugging Face model (config.json + safetensors), optionally with an MLX LoRA adapter beside it
(`adapters/`) and a `kelus.json` whose "system" prompt starts every conversation (the fine-tuned Cide's, which the
site sends too). Runs with MLX on the CPU, like the other evals, so it never shares the GPU with a trainer.
"""
import json
from dataclasses import dataclass
from pathlib import Path

CONTEXT = 4096  # the window Cide 5.1 is tested with, so budgets match


@dataclass
class HFConfig:
    context: int
    vocab_size: int


class HFModel:
    def __init__(self, model, tokenizer, folder, context=CONTEXT, system=None):
        self.model, self.tokenizer, self.folder, self.system = model, tokenizer, folder, system
        self.config = HFConfig(context, len(tokenizer.get_vocab()) if hasattr(tokenizer, 'get_vocab') else 0)

    @classmethod
    def load(cls, folder, adapter=None, gpu=False):
        import mlx.core as mx
        from mlx_lm import load
        if not gpu:
            mx.set_default_device(mx.cpu)
        folder = Path(folder)
        if adapter is None and (folder / 'adapters' / 'adapters.safetensors').exists():
            adapter = folder / 'adapters'
        model, tokenizer = load(str(folder), adapter_path=str(adapter) if adapter else None)
        name = folder.name + (f' + {Path(adapter).name}' if adapter else '')
        settings = json.loads((folder / 'kelus.json').read_text()) if (folder / 'kelus.json').exists() else {}
        header = {'format': 'huggingface', 'metadata': {'display_name': name, 'steps': settings.get('steps'), 'base': str(folder)}}
        return cls(model, tokenizer, folder, system=settings.get('system')), header, {}

    def prepare_prompt(self, messages, reserve=64):
        """The chat template's tokens; older turns are dropped (two at a time) when the reply would not fit."""
        retained = [m for m in messages if m['role'] != 'system'] if self.system else list(messages)
        dropped_before = len(messages) - len(retained)

        def encode(turns):  # text first: newer tokenizers return a dict when asked for tokens
            turns = [{'role': 'system', 'content': self.system}, *turns] if self.system else turns
            text = self.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
            return self.tokenizer.encode(text, add_special_tokens=False)
        tokens = encode(retained)
        reserve = min(reserve, self.config.context // 3)
        while len(tokens) + reserve > self.config.context and len(retained) > 1:
            retained = retained[2:]
            tokens = encode(retained)
        if len(tokens) > self.config.context - 16:
            raise ValueError('This message exceeds the context.')
        return list(tokens), len(messages) - dropped_before - len(retained)

    def generate(self, messages, max_tokens=180, temperature=0.6, top_k=30, seed=42, prefix=''):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        if prefix:
            raise ValueError('prefix is not supported for Hugging Face models')
        tokens, _ = self.prepare_prompt(messages, reserve=max_tokens)
        mx.random.seed(seed)
        sampler = make_sampler(temp=temperature, top_k=top_k if temperature > 0 else 0)
        for response in stream_generate(self.model, self.tokenizer, mx.array(tokens), max_tokens=max_tokens, sampler=sampler):
            if response.text:
                yield response.text
            if response.finish_reason:
                break


def is_hf_folder(path):
    path = Path(path)
    return path.is_dir() and (path / 'config.json').exists() and any(path.glob('*.safetensors'))
