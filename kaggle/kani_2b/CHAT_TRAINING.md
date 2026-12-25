# Kani 2B chat tuning

The completed base is `hashtagpro/kani-2b`: 2,021,986,304 parameters, grown from the project's Otter 4.13 and continued on raw text. Its text-completion loss does not measure conversation quality or factual accuracy.

`build_chat_kernel.py` packages the separate private `hashtagpro/kani-2b-chat` notebook. It reads the base checkpoint directly from attached Kaggle output. It does not download or duplicate the base on the Mac, overwrite the base notebook, or use another model's pretrained weights.

The private input dataset `hashtagpro/kani-2b-chat-data` contains the existing `data/instruct-v21.jsonl` curriculum and its source notices. Opening questions in validation are excluded from training, exact training conversations are deduplicated, and only complete assistant turns that fit 512 tokens are used. This leaves 17,827 usable training conversations; 48 held-out conversations are sampled for validation. Test splits are never used for training or validation.

The run trains rank-16 LoRA adapters on the attention and feed-forward projections, with 23,592,960 trainable parameters, learning rate 0.0002, four conversations per optimizer step, gradient checkpointing, and a 1,200-step target. The training loop stops after 450 minutes at the latest; setup, validation and generation add overhead. The base stays frozen. Native bf16 is used when supported; T4 uses float32 to avoid fp16 instability.

Adapters are saved after step 1, every 100 steps, and at exit. `best.safetensors` keeps an adapter that improved validation loss; `lora.safetensors` holds the latest save. These are adapters, not complete standalone models. They do not include optimizer state for exact training resumption. Nonfinite loss or gradients abort the run and preserve prior saves.

The output directory `kani-2b-chat/` contains adapter weights and metadata, `log.jsonl`, `status.json`, `provenance.json`, the tokenizer, and unscored chat samples. Review both validation loss relative to the chat baseline and generated answers before deployment; learning chat formatting does not establish factual reliability.

With Kaggle credentials for the owning HashtagPro account:

```sh
python3 kaggle/kani_2b/build_chat_kernel.py
kaggle kernels push -p kaggle/kani_2b/chat_kernel --accelerator NvidiaTeslaT4
kaggle kernels status hashtagpro/kani-2b-chat
kaggle kernels logs --follow hashtagpro/kani-2b-chat
```

Focused verification:

```sh
.venv/bin/python kaggle/kani_2b/test_chat_tune.py
```

For the existing local base preview and a downloaded adapter, terminal chat uses the trained role tokens:

```sh
.venv/bin/python kaggle/kani_2b/chat.py --lora path/to/lora.safetensors --ask "Hello!"
```
