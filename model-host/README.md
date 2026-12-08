# Model downloads

Model binaries live in the public `KelusIDE/KelusModelB1` GitHub release
`models-2026-11-05`. The Android release remains independent. `catalog.json`
records every binary's size, SHA-256, filename and local manifest directory.
The release includes each manifest, a checksum file and the project notices.

`kani-models` is a small Cloudflare Worker that streams these fixed GitHub
assets with browser CORS headers. It accepts only known model IDs and their
exact checksums. It cannot proxy arbitrary URLs, forwards no client cookies
or credentials, and does not buffer model binaries into Worker memory.
Versioned responses use immutable browser caching. Worker request quotas
still apply; this is not an unlimited service or a GPU inference endpoint.

The Kani browser runtime also stores verified weights in Cache Storage and
checks their SHA-256 before reuse. Storage eviction, private browsing or a
new model version can require another download. Inference remains local.
The separate voice models continue to use their original download hosts.

## Download weights after cloning

Use Node.js 22+ from the repository root:

```sh
node model-host/download.mjs latest cide
node model-host/download.mjs seal-3
```

The default command downloads Otter 4.13 and Cide 4.5 (about 491 MiB total).
Each file is streamed to a temporary path and checked against the pinned size
and SHA-256 before installation. Existing valid files are reused. A failed
download does not replace existing weights. Pass `--all` for every model in
the catalog (about 2.1 GiB). No Python checkpoints are included in this export.

Before packaging the mobile app, also download `seal-3`, then run
`npm run model --prefix mobile`. The model binaries belong in Releases, not
Git history; the matching manifests remain in source control.

## Release another snapshot

1. Change the release tag in `prepare-release.mjs` for the new snapshot.
2. Run `node model-host/prepare-release.mjs <temporary-staging-directory>`.
   This verifies each local export and stages immutable copies.
3. Create a draft GitHub release with `--latest=false`, then upload the staged
   files. Compare GitHub asset digests with `SHA256SUMS` before publishing.
4. Run `npm test --prefix model-host`, `wrangler types --config
   model-host/wrangler.jsonc --path model-host/worker-configuration.d.ts`,
   and `wrangler deploy --dry-run --config model-host/wrangler.jsonc`.
5. Deploy the Worker, verify a complete binary's SHA-256, then run
   `node model-host/configure-sites.mjs ../Kelus` to update model routes.
6. Build and deploy the affected website hosts. Firebase ignores `b1.bin`
   files; its redirects point to the Worker. Pages also excludes them.
7. Verify a cold browser load and a subsequent cache load. Remove the owned
   temporary staging directory after the release has been verified.

## Add one model without a new snapshot

Publish it in its own release with `--latest=false`, then give its catalog
entry a `tag` naming that release. The Worker and `download.mjs` use a model's
own `tag` before the catalog's. A full snapshot from `prepare-release.mjs`
collects every model under one tag again.

Code changes to the websites do not require reuploading unchanged weights.
Do not replace binaries under an existing checksum or reuse an old snapshot
tag for different contents. Keep the matching JSON manifest with each export.

## Cide Qwen and Aspectus 2 (November 22, 2026)

Release `models-specialists-2026-11-22` contains the Aspectus 2 int8 export and
Cide Qwen v1 browser export. Aspectus 2 describes pictures; it is not an image
generator. Cide Qwen is a Kelus fine-tune of Qwen2.5-Coder-1.5B-Instruct under
Apache-2.0, rather than a Kelus model pretrained from scratch. Its browser
release requires WebGPU with `shader-f16`; the other picker choices remain
available on devices without that support.

`assets.json` pins external ONNX weights and the matching ONNX Runtime WASM
binary. `/assets/{id}/{sha256}/{filename}` accepts only these exact entries,
with the same streaming, immutable caching and CORS handling as `/v1` models.
Small ONNX graphs, tokenizer files, manifests and licenses are served by Pages.
The runtime and weights exceed Pages' per-file limit and stay in Releases.
`configure-sites.mjs` generates both types of redirects and preserves other
Pages routes, including `/train`.

The original Kaggle graph left `kv_cache_dim` symbolic, which Transformers.js
resolved to zero for an empty cache. The published graph fixes this dimension
to 128. `kaggle/cide_qwen_onnx/kernel.py` applies the fix on future exports.
A Chrome WebGPU smoke test loaded the actual int4 weights and generated a
JavaScript addition function. Both exports remain experimental.

## Aspectus visual questions (November 24, 2026)

Release `models-aspectus-vqa-1-2026-11-24` adds our own 196.3M-parameter
visual-question checkpoint as a separate, checksum-pinned 200 MB int8 export.
Image questions use `models/aspectus-vqa-1/`; description requests keep
`models/aspectus-2/`. The manifest records the exact training source and step.

The small validation spot check was 14/28 exact matches, with reading, counting
and arithmetic still unreliable. The web runtime matched the inspected FP32
outputs on four sample images, including known incorrect answers; see the
release evaluation and browser-check files. Treat this as an experimental
visual-answer model, not a reliable worksheet solver. No raw checkpoint needs
to be downloaded to serve this export.

Picture-model downloads use up to three concurrent 4 MiB range requests, with
a timeout and bounded retries per chunk. The runtime verifies exact byte
ranges and the complete SHA-256 before loading or caching the assembled
weights. Text-model download behavior is unchanged.
