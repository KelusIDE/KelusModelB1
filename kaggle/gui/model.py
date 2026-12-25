"""Own Aspectus encoder/decoder plus action, spatial pointer and text-payload heads."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.append(str(Path(__file__).resolve().parents[2] / 'kelus'))
sys.path.append(str(Path(__file__).resolve().parents[1] / 'aspectus'))
from kani_aspectus import Aspectus, read_safetensors
from actions import ACTIONS


class ComputerVision(Aspectus):
    def __init__(self, config, vocab, classes):
        super().__init__(config, vocab, classes)
        self.config = config
        self.gui_style = config['styles'].index('caption')
        width = config['width']
        self.action_head = nn.Linear(width, len(ACTIONS))
        self.pointer_query = nn.Linear(width, width * 2)
        self.pointer_key = nn.Linear(width, width)
        self.pointer_offset = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 4))
        self.label_head.requires_grad_(False)
        self.label_norm.requires_grad_(False)

    def encode(self, pixels):
        x = pixels.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        for i, convolution in enumerate(self.convolutions):
            x = convolution(x)
            if i < 3:
                x = F.gelu(self.convolution_norms[i](x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        x = x.flatten(2).transpose(1, 2) + self.picture_position
        for block in self.encoder:
            x = checkpoint(block, x, use_reentrant=False) if self.training else block(x)
        return self.encoder_norm(x)

    def hidden(self, tokens, picture):
        x = self.token(tokens) + self.token_position[:tokens.shape[1]]
        style = self.style.weight[self.gui_style]
        x = torch.cat([x[:, :1] + style, x[:, 1:]], dim=1)
        for block in self.decoder:
            x = checkpoint(block, x, picture, use_reentrant=False) if self.training else block(x, picture)
        return self.decoder_norm(x)

    def heads(self, hidden, picture, query_index):
        query = hidden[torch.arange(len(hidden), device=hidden.device), query_index]
        pointer_queries = self.pointer_query(query).reshape(len(query), 2, -1)
        logits = torch.einsum('bsd,bpd->bsp', pointer_queries, self.pointer_key(picture)) / math.sqrt(query.shape[-1])
        joint = picture + query[:, None]
        offsets = self.pointer_offset(joint).reshape(len(query), picture.shape[1], 2, 2).transpose(1, 2).sigmoid()
        return self.action_head(query), logits, offsets

    def forward(self, pixels, tokens, answer_mask, query_index, kinds, points, point_mask):
        picture = self.encode(pixels)
        hidden = self.hidden(tokens[:, :-1], picture)
        action_logits, pointer_logits, offsets = self.heads(hidden, picture, query_index)
        side = self.config['image_size'] // 16
        scaled = points.clamp(0, 1 - 1e-6) * side
        cells = scaled.long()
        targets = cells[..., 1] * side + cells[..., 0]
        pointing = F.cross_entropy(pointer_logits.flatten(0, 1), targets.flatten(), reduction='none').reshape_as(point_mask)
        predicted_offsets = offsets.gather(2, targets[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        offset_loss = F.smooth_l1_loss(predicted_offsets, scaled - cells, reduction='none').sum(-1)
        pointer_loss = ((pointing + offset_loss) * point_mask).sum() / point_mask.sum().clamp_min(1)
        payload_logits = F.linear(hidden, self.token.weight).float()
        payload_loss = F.cross_entropy(payload_logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction='none').reshape_as(answer_mask)
        payload_loss = (payload_loss * answer_mask).sum() / answer_mask.sum().clamp_min(1)
        action_loss = F.cross_entropy(action_logits, kinds)
        return action_loss + 2 * pointer_loss + payload_loss, action_logits, pointer_logits, offsets

    def coordinates(self, pointer_logits, offsets):
        side = self.config['image_size'] // 16
        cells = pointer_logits.argmax(-1)
        chosen = offsets.gather(2, cells[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        grid = torch.stack([cells % side, cells // side], dim=-1)
        return (grid + chosen) / side

    @torch.no_grad()
    def predict(self, pixels, question_tokens, allowed=None):
        self.eval()
        picture = self.encode(pixels)
        hidden = self.hidden(question_tokens, picture)
        index = torch.full((len(pixels),), question_tokens.shape[1] - 1, device=pixels.device, dtype=torch.long)
        actions, pointers, offsets = self.heads(hidden, picture, index)
        if allowed is not None:
            actions[:, [i for i, action in enumerate(ACTIONS) if action not in allowed]] = -torch.inf
        kind = int(actions[0].argmax())
        points = self.coordinates(pointers, offsets)[0].tolist()
        result, ids = [], question_tokens
        ended = False
        for _ in range(min(160, self.config['max_tokens'] - ids.shape[1])):
            logits = F.linear(self.hidden(ids, picture)[:, -1], self.token.weight).float()
            logits[:, [256, 257, 259, 260]] = -torch.inf
            token = int(logits[0].argmax())
            if token == 258:
                ended = True
                break
            result.append(token)
            ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
        if not ended:
            raise ValueError('Payload did not terminate within the context')
        return ACTIONS[kind], points, result


def initialize(parent, config, vocab, classes):
    """Reuse only the project's own weights, interpolating the two position tables."""
    model = ComputerVision(config, vocab, classes)
    original = read_safetensors(Path(parent) / 'best.safetensors')
    state = {name: torch.from_numpy((value.transpose(0, 3, 1, 2) if value.ndim == 4 else value).copy()) for name, value in original.items()}
    width = config['width']
    old = state['picture_position']
    side = math.isqrt(old.shape[0])
    state['picture_position'] = F.interpolate(old.T.reshape(1, width, side, side),
                                             size=(config['image_size'] // 16,) * 2, mode='bicubic', align_corners=False).reshape(width, -1).T.contiguous()
    state['token_position'] = F.interpolate(state['token_position'].T[None], size=config['max_tokens'] + 1,
                                           mode='linear', align_corners=False)[0].T.contiguous()
    missing, unexpected = model.load_state_dict(state, strict=False)
    prefixes = ('action_head.', 'pointer_query.', 'pointer_key.', 'pointer_offset.')
    if unexpected or any(not name.startswith(prefixes) for name in missing):
        raise ValueError(f'Parent checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    return model
