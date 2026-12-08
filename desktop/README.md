# Kani for desktop (macOS and Windows)

A native chat assistant written in Rust (egui). It runs Kelus Corp.'s own models on the computer: no account, no
server, works offline after one model download. Chats stay on the computer.

| | |
|---|---|
| Models | Kani Otter 4.13 (chat) and Cide 5.1 (coding), the same int8 files as kani.kelus.org (307 MB each), downloaded from `https://kani.kelus.org/models/<id>/` and checked against `weights_sha256` |
| Engine | `src/engine.rs`, a port of `site/b1.js` (tokenizer in `src/tokenizer.rs`). Greedy replies match the website's engine token for token (`tests/parity.mjs`) |
| Local answers | `src/local.rs`: crisis-support replies (same patterns and text as `site/support.js`), date and time, calculator. These never reach the model |
| Storage | Models: `~/Library/Application Support/org.Kelus.Kani/models` (macOS), `%APPDATA%\Kelus\Kani\data\models` (Windows). Chats and settings: eframe's app storage |

## Look

`src/theme.rs` matches kani.kelus.org: the site's light and dark palettes (follows the system theme), DM Sans, Instrument
Serif and JetBrains Mono (bundled in `assets/fonts/`, SIL Open Font License, licenses alongside), drawn icons, and a
transparent title bar on macOS.

## Build

```sh
curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal
rustup target add aarch64-apple-darwin x86_64-apple-darwin x86_64-pc-windows-gnu
brew install mingw-w64        # for the Windows build
zsh package.sh                # dist/Kani-macOS.zip (universal Kani.app), dist/Kani-Windows.zip (Kani.exe)
```

`cargo run --release` runs it from source. Development without downloading: `KANI_MODEL_DIR=../site/models cargo run --release`
(the app never deletes models in `KANI_MODEL_DIR`).

## Test

```sh
cargo test --release                                # engine, local answers, and the window driven headlessly
cargo test --release real_download -- --ignored     # a real 307 MB download into a temporary folder
KANI_SNAPSHOT_DIR=/some/dir cargo test --release    # also renders screenshots offscreen
# parity with the website's engine:
KANI_MODEL_DIR=../site/models target/release/kani-desktop --ask "hi who are you"
node tests/parity.mjs otter-4-13 "hi who are you" 2>/dev/null
```

## Not done yet

- Not code-signed: macOS asks to confirm the first open (right-click > Open), Windows SmartScreen shows "More info > Run anyway".
- The Windows build is cross-compiled and has not been run on a Windows PC yet. It draws with OpenGL, so it needs a
  graphics driver (any normal PC; bare virtual machines may fail).
- No web search, pictures, voice or Cide on Qwen yet (the website has them).
