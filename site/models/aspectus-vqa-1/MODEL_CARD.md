Experimental Aspectus Visual Questions browser weights, trained from our own Aspectus 2 checkpoint on keluscorp/Kani Aspectus Visual Questions, version 2 (6,000 steps).

Attach an image and ask a question at https://kani.kelus.org. The image and inference stay on the device. Captions retain the original Aspectus 2 model.

This release uses the inspected latest checkpoint, converted to 200 MB int8 weights. On a small 28-question validation spot check it answered 14 exactly. Reading, counting, and arithmetic remained unreliable. This is not a general accuracy benchmark or a reliable homework solver. See the evaluation and browser-check files for actual outputs.

No third-party pretrained vision or OCR weights were used. Training sources: VQA v2 questions/human answers (Antol et al.; Goyal et al.), COCO contributors, and Kelus-rendered practice images. Individual COCO image licenses vary. This release contains weights, not training images.

The JSON manifest, SHA256SUMS and project notices accompany the binary. Original safetensors remain in the Kaggle run; they are not duplicated on the Mac.
