#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/Models"
PKG_PATH="$MODEL_DIR/FaceParsing.mlpackage"

if [[ -d "$PKG_PATH" && -f "$PKG_PATH/Manifest.json" ]]; then
    echo "[FaceParsing] Found cached $PKG_PATH"
    exit 0
fi

mkdir -p "$MODEL_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

URL="https://huggingface.co/mlboydaisuke/coreml-zoo/resolve/main/faceparsing/FaceParsing.mlpackage.zip"
echo "[FaceParsing] Downloading MIT 19-class BiSeNet FaceParsing CoreML (47 MB)..."
curl -fL --progress-bar "$URL" -o "$TMP_DIR/faceparsing.zip"

mkdir -p "$TMP_DIR/extracted"
ditto -xk "$TMP_DIR/faceparsing.zip" "$TMP_DIR/extracted"

FOUND_PKG="$(find "$TMP_DIR/extracted" -maxdepth 4 -name "*.mlpackage" -type d | head -n 1 || true)"
if [[ -z "$FOUND_PKG" ]]; then
    echo "[FaceParsing] ERROR: Could not locate .mlpackage inside downloaded zip."
    exit 1
fi

rm -rf "$PKG_PATH"
ditto "$FOUND_PKG" "$PKG_PATH"
echo "[FaceParsing] Installed 19-class FaceParsing -> $PKG_PATH"
