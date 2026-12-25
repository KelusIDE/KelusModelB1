# Aspectus Computer v1

This trains a screenshot-and-instruction action predictor using the project's own Aspectus 2 checkpoint. The original convolutional encoder, image transformer and text decoder retain their trained weights. New heads learn the action category and two spatial pointers, including drag endpoints. The decoder learns short JSON payloads such as typed text. No third-party pretrained model or OCR weights are loaded.

The first experiment uses real desktop screenshots from the [AgentNet click mirror](https://huggingface.co/datasets/mlfoundations-cua-dev/agentnet-clicks) and [GIMP trajectory mirror](https://huggingface.co/datasets/mlfoundations-cua-dev/agentnet-gimp-trajectories), derived from [OpenCUA / AgentNet](https://huggingface.co/datasets/xlangai/AgentNet), under the original MIT license. Their exact revisions are pinned in `prepare.py`. It samples 16 of the 162 click shards and uses the eight GIMP shards. Raw shards download one at a time on Kaggle and are deleted after conversion.

Training splits use task identifiers, with all frames from a task assigned together. Exact screenshot overlap across splits is removed. The 334 desktop examples from [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2), Apache-2.0, are reserved for final evaluation. They never determine a checkpoint. License text and source credits accompany prepared data.

Screenshots are letterboxed to 448 pixels with coordinate transforms retained in the manifest. Image-position embeddings grow from the parent's 10×10 grid to 28×28 by interpolation. The text context grows to 320 tokens. Loss trains action classification, spatial pointers with offsets, and assistant payload tokens. Task instructions and past actions receive no payload loss. Dataset Python strings are parsed using an allowlist and literal values, never evaluated or executed. Unsupported or ambiguously aligned actions are rejected and counted.

The private Kaggle run is `keluscorp/kani-aspectus-computer-v1`, using the existing KelusCorp credentials and two T4 GPUs. The target is 5,000 optimizer steps, effective batch eight screenshots, float32, initial learning rate 0.00003, and up to seven training hours after preparation. Gradient checkpointing reduces memory use. Nonfinite losses or gradients abort while retaining prior saves. The first step and every 250 steps save a checkpoint; held-out validation loss selects `best.safetensors`.

```sh
.venv/bin/python kaggle/gui/test_gui.py
python3 kaggle/gui/build_kernel.py
kaggle kernels push -p kaggle/gui/kernel --accelerator NvidiaTeslaT4
kaggle kernels status keluscorp/kani-aspectus-computer-v1
kaggle kernels logs --follow keluscorp/kani-aspectus-computer-v1
```

Final evaluation records action accuracy by category, normalized point error, and true bounding-box hit rate on ScreenSpot-v2 desktop. Blank and shuffled-image controls use the same 64 benchmark instructions to check whether the model depends on screenshots. The pseudo bounding boxes in the AgentNet click mirror are not reported as true UI-element boundaries.

For a trained checkpoint, propose one action without executing it:

```sh
.venv/bin/python kaggle/gui/predict.py --model PATH_TO_OUTPUT \
  --image screenshot.png --instruction "Click the search field"
```

The output contains `executed: false` and an action with points on a 0–1000 x,y grid. It matches the existing controller's normalized coordinate convention when that mode is explicitly selected. It is not connected to the computer-input helper. The existing desktop application's approval flow and Stop controls are unchanged.

This is a first training experiment, not a claim of reliable autonomous computer control. The action trajectories are concentrated in GIMP. At 448 pixels, small text and dense professional interfaces remain difficult. Offline next-action accuracy does not measure completing an entire workflow, adapting after a wrong action, payload correctness during free generation, or safe live operation. Those require additional evaluation before enabling the model in the app.
