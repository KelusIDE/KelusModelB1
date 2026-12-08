Kani Multilingual 8 (experimental)
==================================

Released as an optional model on 2026-11-08. Otter 4.12 remains the default.

205,588,480 parameters, original 4,096-token BPE vocabulary, 1,024-token context; 3,000 additional instruction steps on 27,866 training conversations. Export: per-channel int8, 206,397,440 bytes. Own Kani weights continued from Otter 4.12; no other pretrained model weights imported.

Targets: English, Korean, Japanese, Simplified Chinese, Spanish, French, German and Portuguese. Source Chinese scripts can be mixed. Only 113 Korean training conversations survived filtering.

All eight held-out language losses improved, but generated paragraph/arithmetic probes showed repetition, malformed language and wrong answers. Fluency is NOT verified. These are not eight reliably supported languages. Held-out means disjoint from this run; prior parent exposure is not fully known. Do not infer translation quality from loss. See evaluation.json for actual saved outputs, and comparison.json for per-language losses.

Kani Multilingual 8 continues Kani Otter 4.12 and was trained in part on original annotations from Aya by Cohere For AI and its contributors (https://huggingface.co/datasets/CohereLabs/aya_dataset), revision f9ea04583f02a8f86404ff6c58bf75fe637df8a2, and OASST2 by OpenAssistant and its contributors (https://huggingface.co/datasets/OpenAssistant/oasst2), both licensed under Apache-2.0. Conversations were filtered, deduplicated, reformatted and sampled equally by language. Inherited Otter 4.12 source attributions, including SODA (CC BY 4.0), still apply.

Model weight SHA-256: d8da3e3394cd7403be9373494efee725365a0e623970a48902290828d652881b
Source checkpoint SHA-256: f9ef08d9e9fc6eea5c63facfdc2e84161788064efc17d1bbfa509e5f5c7c4a0f
