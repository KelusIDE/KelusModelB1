# Aspectus printed arithmetic training

Run: https://www.kaggle.com/code/keluscorp/kani-aspectus-math-v1

Continues Kelus's own evaluated `aspectus-vqa/latest.safetensors` from
`keluscorp/kani-aspectus-visual-questions`. No external pretrained weights are
used. Training uses PyTorch on Kaggle; checkpoints are not downloaded to the Mac.

The curriculum first emphasizes number and expression reading, then solving.
It covers printed numbers 0–999, two-digit addition and subtraction, multiplication
tables through 12, and exact division. Training balances operation categories and
reserves 10% of sampling weight for the parent's VQAv2 photo questions. This is a
focused arithmetic experiment, not a general handwriting or homework solver.

Expression groups determine train/validation/test splits. Paraphrases and render
variants of an expression stay together; reversed commutative operands also stay
together. Training uses a sans font; validation and test use a serif font. Images
have varied placement, contrast, slight rotation and blur, and horizontal or
vertical addition/subtraction layouts.

The notebook runs data and actual GPU optimizer tests before preparing the full
dataset. The target is 6,000 optimizer steps, batch 4 with 8 accumulation passes,
and an 8.5-hour training/evaluation budget. T4 training uses FP32 to avoid the
parent's previously observed FP16 overflow. Checkpoints are saved after step 1
and every 100 steps, with model, optimizer, RNG and dataset fingerprint. The
current trainer starts from the parent; restoring an interrupted optimizer
checkpoint requires a follow-up resume implementation.

Validation reports actual greedy answers every 500 steps. The final held-out test
reports number reading, operand reading, expression reading and each of the four
operations separately. Blank-image comparisons check whether the picture affects
answers. A synthetic gate requires at least 90% exact match in every category;
passing it alone does not release the model. Real uploaded worksheet evaluation
and preservation of photo-question behavior are still required before shipping.

Artifacts under `/kaggle/working/aspectus-math`:

- `checkpoint.pt`: model, optimizer, RNG, step and data fingerprint
- `latest.safetensors`: final candidate in Aspectus's MLX weight layout
- `best.safetensors`: saved only when validation loss improves on the parent
- `baseline.json`, `evaluation.json`, `data-summary.json`, `status.json`
- `config.json`, `classes.json`, `tokenizer.json`

Build and submit using the configured KelusCorp Kaggle credentials:

```sh
python3 -m unittest discover -s tests -p test_aspectus_math.py -v
python3 kaggle/aspectus/build_math_kernel.py
kaggle kernels push -p kaggle/aspectus/math_kernel --accelerator NvidiaTeslaT4
kaggle kernels status keluscorp/kani-aspectus-math-v1
kaggle kernels logs keluscorp/kani-aspectus-math-v1 --follow
```

Local tests skip the GPU optimizer test when PyTorch is unavailable. That test
runs on Kaggle using a tiny temporary model before the real parent is loaded.

Version 2 passed all four preflight tests on a Tesla T4 and entered the real
training loop. Its dataset contains 65,124 synthetic training question/answer
pairs plus 8,000 photo-question replay pairs. The initial held-out validation
sample is 50 questions; the final test sample is 87. The parent answered 1/50
validation questions exactly (2%), with answer loss 6.493. Step 1 had finite
training loss 5.159. These are startup measurements, not improvement results.
