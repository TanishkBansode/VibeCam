#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/Models"
PKG_PATH="$MODEL_DIR/DepthAnythingV3_small_504.mlpackage"

if [[ -d "$PKG_PATH" && -f "$PKG_PATH/Manifest.json" ]]; then
    echo "[DA3] Found cached $PKG_PATH"
    exit 0
fi

mkdir -p "$MODEL_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

URL="https://huggingface.co/mlboydaisuke/coreml-zoo/resolve/main/depth_anything_v3/DepthAnythingV3_small_504.mlpackage.zip"
echo "[DA3] Downloading Apache-2.0 Depth Anything 3 Small (44 MB CoreML)..."
curl -fL --progress-bar "$URL" -o "$TMP_DIR/da3_small.zip"

mkdir -p "$TMP_DIR/extracted"
ditto -xk "$TMP_DIR/da3_small.zip" "$TMP_DIR/extracted"

FOUND_PKG="$(find "$TMP_DIR/extracted" -maxdepth 4 -name "*.mlpackage" -type d | head -n 1 || true)"
if [[ -z "$FOUND_PKG" ]]; then
    echo "[DA3] ERROR: Could not locate .mlpackage inside downloaded zip."
    exit 1
fi

rm -rf "$PKG_PATH"
ditto "$FOUND_PKG" "$PKG_PATH"
echo "[DA3] Installed Depth Anything 3 Small -> $PKG_PATH"
