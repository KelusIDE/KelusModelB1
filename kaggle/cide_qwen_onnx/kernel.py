"""Cide on Qwen: browser files (Kaggle, CPU only). Merges the LoRA adapter from keluscorp/kani-cide-qwen into
Qwen/Qwen2.5-Coder-1.5B-Instruct, then exports ONNX and quantizes it to q4f16 with transformers.js's own conversion
scripts (tag 3.7.6, pinned with their requirements), the format web/src/qwenModel.ts loads with WebGPU.
Output: cide-qwen-web/ (config, tokenizer, onnx/model_q4f16.onnx). Nothing is deployed from here."""
import glob
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import urllib.request

SCRIPTS = 'https://raw.githubusercontent.com/huggingface/transformers.js/3.7.6/scripts/'
work = Path('/kaggle/working')  # output (20 GB cap): only the finished files
scratch = Path('/tmp/cide-qwen-onnx')  # the big middle steps: tools, fp32 merge, fp32 export
scratch.mkdir(parents=True, exist_ok=True)


REPORT = work / 'report.txt'  # small, so the Mac can read why a run failed without downloading big files


def run(*args, **kw):
    line = '$ ' + ' '.join(map(str, args))[:300]
    print(line, flush=True)
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True, **kw)
    print(done.stdout[-20000:], done.stderr[-20000:], sep='\n', flush=True)
    with REPORT.open('a') as out:
        out.write(f'{line}\nexit {done.returncode}\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}\n\n')
    if done.returncode:
        raise SystemExit(f'failed: {line}')


# transformers.js's pinned tools (onnx 1.17, onnxruntime 1.20) have no builds for Kaggle's Python 3.13: run them in
# a Python 3.11 environment made with uv.
run(sys.executable, '-m', 'pip', 'install', '-q', 'uv')
env = scratch / 'py311'
run(sys.executable, '-m', 'uv', 'venv', '--python', '3.11', env)
PY = env / 'bin' / 'python'
run(sys.executable, '-m', 'uv', 'pip', 'install', '--python', PY, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.5.1')
run(sys.executable, '-m', 'uv', 'pip', 'install', '--python', PY, 'transformers==4.49.0', 'onnxruntime==1.20.1', 'onnx==1.17.0',
    'onnxslim==0.1.48', 'tqdm==4.67.1', 'numpy==2.2.6', 'peft==0.14.0', 'accelerate==1.3.0', 'sentencepiece', 'protobuf',
    'optimum@git+https://github.com/huggingface/optimum.git@b04feaea78cda58d79b8da67dca3fd0c4ab33435')

try:
    scripts = scratch / 'scripts'
    scripts.mkdir(exist_ok=True)
    (scripts / '__init__.py').write_text('')
    for name in ('convert.py', 'quantize.py', 'float16.py', 'utils.py'):
        urllib.request.urlretrieve(SCRIPTS + name, scripts / name)
    # optimum's post-processing (de-duplicating Qwen's tied embedding) re-serializes the whole fp32 model as one
    # protobuf and fails above 2 GB; it is optional, so skip it (the lm_head copy is quantized to 4 bits anyway).
    convert = (scripts / 'convert.py').read_text()
    assert convert.count('main_export(**export_kwargs)') == 1
    (scripts / 'convert.py').write_text(convert.replace('main_export(**export_kwargs)', 'main_export(**export_kwargs, no_post_process=True)'))

    adapter = sorted(glob.glob('/kaggle/input/**/cide-qwen/adapter/adapter_model.safetensors', recursive=True))
    if not adapter:
        raise SystemExit('attach the output of keluscorp/kani-cide-qwen (cide-qwen/adapter)')
    adapter = Path(adapter[0]).parent
    merged = scratch / 'cide-qwen-merged'
    run(PY, '-c', textwrap.dedent(f'''
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, "{adapter}").merge_and_unload()
    model.save_pretrained("{merged}", safe_serialization=True)
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct").save_pretrained("{merged}")
    print("merged", sum(p.numel() for p in model.parameters()))
    '''))
    # 4-bit WebGPU model with ONNX Runtime GenAI's model builder: it quantizes layer by layer, so it fits in Kaggle's
    # 30 GB RAM (transformers.js's q4f16 step loads and copies the whole fp32 export and was killed).
    gen = scratch / 'gen311'
    run(sys.executable, '-m', 'uv', 'venv', '--python', '3.11', gen)
    GEN = gen / 'bin' / 'python'
    run(sys.executable, '-m', 'uv', 'pip', 'install', '--python', GEN, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.9.1')
    run(sys.executable, '-m', 'uv', 'pip', 'install', '--python', GEN, 'onnxruntime-genai==0.19.0', 'onnx', 'onnx-ir', 'transformers', 'numpy<2.3', 'sentencepiece', 'protobuf')
    built = scratch / 'built'
    run(GEN, '-m', 'onnxruntime_genai.models.builder', '-i', merged, '-o', built, '-p', 'int4', '-e', 'webgpu', '-c', scratch / 'cache')
    web = work / 'cide-qwen-web'
    (web / 'onnx').mkdir(parents=True, exist_ok=True)
    for f in merged.iterdir():
        if f.is_file() and f.suffix in ('.json', '.txt', '.jinja'):
            shutil.copy(f, web / f.name)
    for f in built.glob('*.json'):
        shutil.copy(f, web / ('genai_' + f.name if f.name != 'genai_config.json' else f.name))
    # transformers.js loads onnx/model_q4f16.onnx with its weights in onnx/model_q4f16.onnx_data: point the graph there.
    run(GEN, '-c', textwrap.dedent(f'''
    import onnx, shutil, json
    config_path = "{web}/config.json"
    with open(config_path) as f:
        config = json.load(f)
    config["transformers.js_config"] = {{"use_external_data_format": True, "kv_cache_dtype": "float16"}}
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    m = onnx.load("{built}/model.onnx", load_external_data=False)
    for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param == "kv_cache_dim":
                d.dim_value = 128
    names = set()
    for t in m.graph.initializer:
        for e in t.external_data:
            if e.key == "location":
                names.add(e.value); e.value = "model_q4f16.onnx_data"
    assert len(names) == 1, names
    # transformers.js makes the empty first cache from the declared input shapes; a named size it does not know
    # becomes 0, so the head size must be a number (GroupQueryAttention then fails with "got 0 expected 128").
    for v in list(m.graph.input) + list(m.graph.output):
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param == "kv_cache_dim":
                d.Clear(); d.dim_value = 128
    onnx.save(m, "{web}/onnx/model_q4f16.onnx")
    shutil.copy("{built}/" + names.pop(), "{web}/onnx/model_q4f16.onnx_data")
    print("inputs", [i.name for i in m.graph.input][:6], "outputs", [o.name for o in m.graph.output][:4])
    print("ops", sorted({{n.op_type for n in m.graph.node}}))
    '''))
    import json
    config = json.loads((web / 'config.json').read_text())
    config['head_dim'] = config['hidden_size'] // config['num_attention_heads']
    config['transformers.js_config'] = {'use_external_data_format': True, 'kv_cache_dtype': {'q4f16': 'float16'}}
    (web / 'config.json').write_text(json.dumps(config, indent=2))
    for f in sorted(web.rglob('*')):
        print(f.relative_to(web), f.stat().st_size if f.is_file() else '')
finally:
    shutil.rmtree(scratch, ignore_errors=True)
