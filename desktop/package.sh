#!/bin/zsh
# Build Kani for desktop and package it into dist/:
#   Kani-macOS.zip    Kani.app, universal (Apple silicon + Intel), ad-hoc signed
#   Kani-Windows.zip  Kani.exe for 64-bit Windows 10 and 11
# Needs: rustup targets aarch64-apple-darwin x86_64-apple-darwin x86_64-pc-windows-gnu, and mingw-w64 for Windows.
# `zsh package.sh mac` or `zsh package.sh windows` builds one.
set -euo pipefail
cd "${0:A:h}"
export PATH="$HOME/.cargo/bin:$PATH"
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
WHAT=${1:-all}
mkdir -p dist

# ONNX Runtime (Microsoft, MIT) for voice chat: the official NuGet package, checked, unpacked into target/onnxruntime.
ORT_VERSION=1.31.1
ORT_SHA256=6871ccbc97f3d5bdb4095a1dcec33aa78d56f6ed8de5980ef5fa1d9f2e7c679a
ORT=target/onnxruntime
if [[ ! -f $ORT/osx-arm64/libonnxruntime.dylib || ! -f $ORT/win-x64/onnxruntime.dll ]]; then
  mkdir -p $ORT
  curl -fL --retry 3 -o $ORT/ort.nupkg "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg"
  echo "$ORT_SHA256  $ORT/ort.nupkg" | shasum -a 256 -c -
  unzip -oj $ORT/ort.nupkg runtimes/osx-arm64/native/libonnxruntime.dylib -d $ORT/osx-arm64
  unzip -oj $ORT/ort.nupkg runtimes/win-x64/native/onnxruntime.dll -d $ORT/win-x64
  unzip -oj $ORT/ort.nupkg LICENSE ThirdPartyNotices.txt -d $ORT
  rm $ORT/ort.nupkg
fi

if [[ $WHAT == all || $WHAT == mac ]]; then
  cargo build --release --target aarch64-apple-darwin
  cargo build --release --target x86_64-apple-darwin
  APP=dist/Kani.app
  rm -rf "${APP:?}"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP/Contents/Frameworks"
  cp $ORT/osx-arm64/libonnxruntime.dylib "$APP/Contents/Frameworks/"
  cp $ORT/LICENSE "$APP/Contents/Resources/ONNXRUNTIME-LICENSE.txt"
  cp $ORT/ThirdPartyNotices.txt "$APP/Contents/Resources/ONNXRUNTIME-NOTICES.txt"
  lipo -create -output "$APP/Contents/MacOS/Kani" \
    target/aarch64-apple-darwin/release/kani-desktop target/x86_64-apple-darwin/release/kani-desktop
  ICONSET=$(mktemp -d)/Kani.iconset
  mkdir -p "$ICONSET"
  for size in 16 32 128 256 512; do
    sips -z $size $size ../brand/kani-otter-4/kani-otter-4-1024.png --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
    sips -z $((size * 2)) $((size * 2)) ../brand/kani-otter-4/kani-otter-4-1024.png --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/Kani.icns"
  cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Kani</string>
  <key>CFBundleDisplayName</key><string>Kani</string>
  <key>CFBundleIdentifier</key><string>org.kelus.kani</string>
  <key>CFBundleExecutable</key><string>Kani</string>
  <key>CFBundleIconFile</key><string>Kani</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.productivity</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>Kani listens when you click the microphone, to turn what you say into a message. The sound stays on this computer.</string>
  <key>NSHumanReadableCopyright</key><string>Kelus Corp.</string>
</dict>
</plist>
EOF
  codesign --force --deep --sign - "$APP"
  rm -f dist/Kani-macOS.zip
  ditto -c -k --keepParent "$APP" dist/Kani-macOS.zip
  echo "dist/Kani-macOS.zip ($(du -h dist/Kani-macOS.zip | cut -f1))"
fi

if [[ $WHAT == all || $WHAT == windows ]]; then
  cargo build --release --target x86_64-pc-windows-gnu
  STAGE=$(mktemp -d)/Kani
  mkdir -p "$STAGE"
  cp target/x86_64-pc-windows-gnu/release/kani-desktop.exe "$STAGE/Kani.exe"
  cp $ORT/win-x64/onnxruntime.dll "$STAGE/"
  cp $ORT/LICENSE "$STAGE/ONNXRUNTIME-LICENSE.txt"
  cp $ORT/ThirdPartyNotices.txt "$STAGE/ONNXRUNTIME-NOTICES.txt"
  rm -f dist/Kani-Windows.zip
  (cd "${STAGE:h}" && zip -qr - Kani) > dist/Kani-Windows.zip
  echo "dist/Kani-Windows.zip ($(du -h dist/Kani-Windows.zip | cut -f1))"
fi
