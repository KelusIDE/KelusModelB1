"""Chat with Kani 2B (preview) in a terminal, on this computer's GPU (Apple MPS or CUDA) or CPU.

    python kaggle/kani_2b/chat.py                                   # base model, example-turn prompt
    python kaggle/kani_2b/chat.py --lora training-runs/kani-2b/chat-lora/lora.safetensors   # chat-tuned
    python kaggle/kani_2b/chat.py --ask "Why is the sky blue?" --ask "And sunsets?"         # questions, then exit

The preview is a base model: it continues text and was never chat-tuned. Without --lora, a short script of example turns
(FEW_SHOT) shows it the pattern "User: ... / Kani: ...", and it keeps that pattern. With --lora (chat_tune.py's adapter
merged into the weights) it uses the real chat tokens instead: BOS, USER question, ASSISTANT reply, EOS. Past tokens are
cached, so each new word costs one step through the 40 layers instead of re-reading the whole conversation.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kani_advanced as ka  # noqa: E402

FEW_SHOT = """The following is a conversation between a curious student and Kani, a friendly AI assistant made by Kelus Corp. \
Kani answers in one to three clear, correct sentences.

User: Hi! Who are you?
Kani: Hi! I'm Kani, an AI made by Kelus Corp. I'm here to help you learn and answer questions.

User: What is the capital of Japan?
Kani: The capital of Japan is Tokyo.

User: Why do we have seasons?
Kani: Earth is tilted, so as it orbits the Sun each half of the planet takes turns getting more direct sunlight. That makes summer and winter.
"""
STOPS = ('\nUser', '\n\n', '\nKani:')


class Chat:
    def __init__(self, folder, device, dtype, lora=None, tokenizer_path=None):
        self.tokenizer = ka.Tokenizer.load(tokenizer_path or Path(folder) / 'kani_tokenizer.json')
        from chat_tune import load_model
        net = load_model(folder, device, dtype).eval()
        if lora:
            from chat_tune import merge_lora
            merge_lora(net, lora)
        self.net, self.tuned, self.device = net, bool(lora), device
        self.cos, self.sin = net.cos.to(device), net.sin.to(device)
        self.cache, self.ids = [None] * len(net.blocks), []

    @torch.no_grad()
    def feed(self, ids):
        """Brings the cache to `ids` (reusing the longest shared start) and returns logits for the next token."""
        keep = 0
        while keep < min(len(self.ids), len(ids) - 1) and self.ids[keep] == ids[keep]:
            keep += 1
        self.cache = [None if c is None or keep == 0 else (c[0][:, :, :keep], c[1][:, :, :keep]) for c in self.cache]
        new, net, t = ids[keep:], self.net, len(ids) - keep
        x = net.token(torch.tensor([new], device=self.device))
        cos, sin = self.cos[keep:keep + t], self.sin[keep:keep + t]
        mask = torch.ones(t, keep + t, dtype=torch.bool, device=self.device).tril(keep)
        for i, block in enumerate(net.blocks):
            b, _, d = x.shape
            h = block.norm1(x)
            q, k, v = (layer(h).view(b, t, block.heads, d // block.heads).transpose(1, 2) for layer in (block.q, block.k, block.v))
            q, k = ka.rotate(q, cos, sin).to(v.dtype), ka.rotate(k, cos, sin).to(v.dtype)
            if self.cache[i] is not None:
                k, v = torch.cat([self.cache[i][0], k], 2), torch.cat([self.cache[i][1], v], 2)
            self.cache[i] = (k, v)
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, t, d)
            x = x + block.projection(mixed)
            x = x + block.down(F.gelu(block.up(block.norm2(x)), approximate='tanh'))
        self.ids = list(ids)
        return F.linear(net.final(x[0, -1]), net.token.weight).float()

    def prompt(self, history, question):
        if self.tuned:
            ids = [ka.BOS]
            for q, a in history:
                ids += [ka.USER] + self.tokenizer.encode(q) + [ka.ASSISTANT] + self.tokenizer.encode(a) + [ka.EOS]
            return ids + [ka.USER] + self.tokenizer.encode(question) + [ka.ASSISTANT]
        text = FEW_SHOT + ''.join(f'\nUser: {q}\nKani: {a}\n' for q, a in history) + f'\nUser: {question}\nKani:'
        return [ka.BOS] + self.tokenizer.encode(text)

    def reply(self, history, question, temperature=0.7, top_k=40, penalty=1.15, max_tokens=200, stream=print):
        ids = self.prompt(history, question)
        while len(ids) + max_tokens > self.net.context and history:  # keep the newest turns that fit
            history = history[1:]
            ids = self.prompt(history, question)
        if len(ids) >= self.net.context:
            raise ValueError('Question exceeds the model context; shorten it')
        logits = self.feed(ids)
        out, shown, text = [], 0, ''
        for _ in range(min(max_tokens, self.net.context - len(ids))):
            for token in set(out[-64:]):
                logits[token] = logits[token] / penalty if logits[token] > 0 else logits[token] * penalty
            logits[[ka.PAD, ka.BOS, ka.USER, ka.ASSISTANT]] = -float('inf')
            values, indices = logits.topk(min(top_k, logits.numel()))
            token = int(logits.argmax()) if temperature == 0 else int(indices[torch.multinomial((values / temperature).softmax(-1), 1)])
            if token == ka.EOS:
                break
            out.append(token)
            text = self.tokenizer.decode(out)
            if not self.tuned and any(s in text for s in STOPS):
                text = min((text.split(s)[0] for s in STOPS), key=len)
                break
            safe = len(text.rstrip('�'))
            if not self.tuned and '\n' in text[shown:]:  # a newline may start "User:": hold it back until we know
                safe = min(safe, text.rindex('\n'))
            if safe > shown:
                stream(text[shown:safe], end='', flush=True)
                shown = safe
            logits = self.feed(ids + out)
        stream(text[shown:].rstrip())
        return text.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='training-runs/kani-2b/preview')
    p.add_argument('--lora', help="chat_tune.py's lora.safetensors (lora.json beside it)")
    p.add_argument('--ask', action='append', help='ask a question, print the answer, exit after the last (repeatable)')
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--voice', nargs='?', const='Samantha', help='read each reply aloud with macOS say (optional voice name)')
    a = p.parse_args()
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = (torch.bfloat16 if device == 'mps' or (device == 'cuda' and torch.cuda.is_bf16_supported())
             else torch.float32)
    torch.manual_seed(a.seed)
    started = time.time()
    chat = Chat(a.model, device, dtype, a.lora)
    print(f'Kani 2B preview{" (chat-tuned)" if a.lora else ""} · {sum(p.numel() for p in chat.net.parameters()):,} parameters'
          f' · {device} · loaded in {time.time() - started:.0f} s. Type "new" to start over, "quit" to leave.')
    history = []
    questions = iter(a.ask) if a.ask else iter(lambda: input('\nYou: ').strip(), None)
    for question in questions:
        if question.lower() in ('quit', 'exit'):
            break
        if question.lower() == 'new':
            history = []
            continue
        if not question:
            continue
        if a.ask:
            print(f'\nYou: {question}')
        print('Kani 2B: ', end='', flush=True)
        began = time.time()
        answer = chat.reply(history, question, temperature=a.temperature)
        history.append((question, answer))
        if a.voice and answer:
            subprocess.run(['say', '-v', a.voice, answer], check=False)
        if a.ask:
            print(f'  [{time.time() - began:.1f} s]')


if __name__ == '__main__':
    main()
