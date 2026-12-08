"""A PEFT LoRA adapter (from cide_qwen_train.py on Kaggle) as an MLX adapter, so mlx-lm and kelus/hf_model.py can test it
on the Mac on top of the base model's own files: no 3 GB merged copy.

PEFT keeps lora_A as (rank, in) and lora_B as (out, rank) and adds (alpha / rank) * B A x; mlx-lm keeps lora_a as
(in, rank) and lora_b as (rank, out) and adds scale * (x a) b. So a = A^T, b = B^T, scale = alpha / rank.

    python kaggle/cide_qwen/peft_to_mlx.py ADAPTER_DIR OUT_DIR
"""
import json
from pathlib import Path
import re
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

NAME = re.compile(r'^base_model\.model\.(model\.layers\.(\d+)\.(\w+\.\w+))\.lora_([AB])\.weight$')


def convert(adapter, out):
    adapter, out = Path(adapter), Path(out)
    config = json.loads((adapter / 'adapter_config.json').read_text())
    rank, alpha = config['r'], config['lora_alpha']
    if config.get('use_dora') or config.get('use_rslora'):
        raise SystemExit('only plain LoRA adapters are converted')
    weights, keys, layers = {}, set(), set()
    for name, value in load_file(str(adapter / 'adapter_model.safetensors')).items():
        match = NAME.match(name)
        if not match:
            raise SystemExit(f'unexpected adapter weight {name}')
        path, layer, key, which = match.groups()
        weights[f'{path}.lora_{which.lower()}'] = np.ascontiguousarray(value.astype(np.float32).T)
        keys.add(key)
        layers.add(int(layer))
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out / 'adapters.safetensors'))
    count = max(layers) + 1
    if layers != set(range(count)):
        raise SystemExit(f'adapter covers layers {sorted(layers)}, not all of the first {count}')
    (out / 'adapter_config.json').write_text(json.dumps({
        'fine_tune_type': 'lora', 'num_layers': count,
        'lora_parameters': {'rank': rank, 'scale': alpha / rank, 'dropout': 0.0, 'keys': sorted(keys)},
        'converted_from': str(adapter)}, indent=1))
    print(f'{len(weights)} matrices, {count} layers, keys {sorted(keys)}, rank {rank}, scale {alpha / rank} -> {out}')


if __name__ == '__main__':
    convert(*sys.argv[1:3])
