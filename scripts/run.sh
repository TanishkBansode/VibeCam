#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_CONFIG="${1:-release}"
APP_DIR="$ROOT_DIR/.build/VibeCam.app"

"$ROOT_DIR/scripts/fetch_syphon.sh"
"$ROOT_DIR/scripts/fetch_faceparsing.sh"
"$ROOT_DIR/scripts/fetch_lineart.sh"

echo "[VibeCam] Building ($BUILD_CONFIG)..."
cd "$ROOT_DIR"
swift build -c "$BUILD_CONFIG"

BIN_PATH="$ROOT_DIR/.build/$BUILD_CONFIG/VibeCam"
mkdir -p "$APP_DIR/Contents/MacOS"
mkdir -p "$APP_DIR/Contents/Resources/Shaders"
mkdir -p "$APP_DIR/Contents/Frameworks"

cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/VibeCam"
cp "$ROOT_DIR/Info.plist" "$APP_DIR/Contents/Info.plist"
rm -f "$APP_DIR/Contents/Resources/Shaders/"*.metal
cp "$ROOT_DIR/Sources/VibeCam/Shaders/"*.metal "$APP_DIR/Contents/Resources/Shaders/"

if [[ -d "$ROOT_DIR/Frameworks/Syphon.framework" ]]; then
    rm -rf "$APP_DIR/Contents/Frameworks/Syphon.framework"
    ditto "$ROOT_DIR/Frameworks/Syphon.framework" "$APP_DIR/Contents/Frameworks/Syphon.framework"
    codesign --force --deep --sign - "$APP_DIR/Contents/Frameworks/Syphon.framework" >/dev/null 2>&1 || true
fi

codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

echo "[VibeCam] Launching app (19-class FaceParsing + Neural LineArt + Frequency Separation + Syphon)..."
VIBECAM_SHADER_DIR="$ROOT_DIR/Sources/VibeCam/Shaders" \
VIBECAM_MODEL_DIR="$ROOT_DIR/Models" \
VIBECAM_SYPHON_FRAMEWORK="$APP_DIR/Contents/Frameworks/Syphon.framework" \
    "$APP_DIR/Contents/MacOS/VibeCam"
