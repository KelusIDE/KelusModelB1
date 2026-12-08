"""Add identity residual blocks to our own trained transformer, verifying parity."""
import json
import torch
from torch import nn
from kaggle.kani_advanced import Block


def deepen(net, header, layers):
    old = len(net.blocks)
    if not old < layers <= 24:
        raise ValueError('Expected increased depth, up to 24 layers')
    before_count = sum(p.numel() for p in net.parameters())
    ids = torch.tensor([[261, 32, 71, 98]], dtype=torch.long, device=net.token.weight.device)
    net.eval()
    with torch.no_grad():
        before = net(ids).clone()
    added, blocks = layers - old, []
    for i, block in enumerate(net.blocks):
        blocks.append(block)
        if (i + 1) * added // old > i * added // old:
            fresh = Block(header['config']['width'], header['config']['heads']).to(net.token.weight.device)
            with torch.no_grad():
                fresh.projection.weight.zero_(); fresh.down.weight.zero_()
            blocks.append(fresh)
    net.blocks = nn.ModuleList(blocks)
    with torch.no_grad():
        after = net(ids)
    torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-6)
    header = json.loads(json.dumps(header))
    header['config']['layers'] = layers
    report = {'parent_parameters': before_count, 'parameters': sum(p.numel() for p in net.parameters()),
              'parent_layers': old, 'layers': layers, 'initial_logits_max_error': float((before - after).abs().max()),
              'initialization': 'Existing Kani weights plus identity residual blocks', 'release_approved': False}
    net.checkpointing = True
    net.train()
    return net, header, report
