#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/Models"
PKG_PATH="$MODEL_DIR/FaceParsing_logits64.mlpackage"
PTH_PATH="$MODEL_DIR/79999_iter.pth"
VENV_DIR="$ROOT_DIR/.venv-export"
EXPECTED_SHA="468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"

if [[ -d "$PKG_PATH" && -f "$PKG_PATH/Manifest.json" ]]; then
    echo "[FaceParsing] Found cached $PKG_PATH"
    exit 0
fi

mkdir -p "$MODEL_DIR"

if [[ ! -f "$PTH_PATH" ]] || [[ "$(shasum -a 256 "$PTH_PATH" | awk '{print $1}')" != "$EXPECTED_SHA" ]]; then
    URL="https://huggingface.co/vivym/face-parsing-bisenet/resolve/main/79999_iter.pth"
    echo "[FaceParsing] Downloading MIT BiSeNet weights (79999_iter.pth, 51 MB)..."
    curl -fL --progress-bar "$URL" -o "$PTH_PATH.tmp"
    mv "$PTH_PATH.tmp" "$PTH_PATH"
    if [[ "$(shasum -a 256 "$PTH_PATH" | awk '{print $1}')" != "$EXPECTED_SHA" ]]; then
        echo "[FaceParsing] ERROR: 79999_iter.pth SHA-256 verification failed!" >&2
        exit 1
    fi
fi

DEPS=("numpy<2" "torch" "coremltools>=8.0" "pillow")
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    if command -v uv >/dev/null 2>&1; then
        echo "[FaceParsing] Provisioning isolated Python 3.12 export venv via uv..."
        uv venv --python 3.12 "$VENV_DIR"
        uv pip install --python "$VENV_DIR/bin/python" "${DEPS[@]}"
    else
        PY_BIN=""
        for candidate in python3.12 python3.11 python3.10 python3; do
            if command -v "$candidate" >/dev/null 2>&1; then
                PY_BIN="$(command -v "$candidate")"
                break
            fi
        done
        if [[ -z "$PY_BIN" ]]; then
            echo "[FaceParsing] ERROR: Neither uv nor python3 found. Install uv (brew install uv) and re-run."
            exit 1
        fi
        "$PY_BIN" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
        "$VENV_DIR/bin/pip" install "${DEPS[@]}"
    fi
else
    if ! "$VENV_DIR/bin/python" -c "import PIL" 2>/dev/null; then
        if command -v uv >/dev/null 2>&1; then
            uv pip install --python "$VENV_DIR/bin/python" pillow
        else
            "$VENV_DIR/bin/pip" install pillow
        fi
    fi
fi

echo "[FaceParsing] Exporting 79999_iter.pth -> $PKG_PATH (MLProgram FP16, [1, 19, 64, 64] logits)..."
"$VENV_DIR/bin/python" "$ROOT_DIR/scripts/export_faceparsing.py" "$PTH_PATH" "$PKG_PATH"
