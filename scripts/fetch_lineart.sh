#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/Models"
PKG_PATH="$MODEL_DIR/LineArt_512x288.mlpackage"
PTH_PATH="$MODEL_DIR/sk_model.pth"
VENV_DIR="$ROOT_DIR/.venv-export"

if [[ -d "$PKG_PATH" && -f "$PKG_PATH/Manifest.json" ]]; then
    echo "[LineArt] Found cached $PKG_PATH"
    exit 0
fi

mkdir -p "$MODEL_DIR"

if [[ ! -f "$PTH_PATH" ]]; then
    URL="https://huggingface.co/lllyasviel/Annotators/resolve/main/sk_model.pth"
    echo "[LineArt] Downloading MIT Informative Drawings weights (17 MB)..."
    curl -fL --progress-bar "$URL" -o "$PTH_PATH.tmp"
    mv "$PTH_PATH.tmp" "$PTH_PATH"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    if command -v uv >/dev/null 2>&1; then
        echo "[LineArt] Provisioning isolated Python 3.12 export venv via uv..."
        uv venv --python 3.12 "$VENV_DIR"
        uv pip install --python "$VENV_DIR/bin/python" "numpy<2" torch coremltools
    else
        PY_BIN=""
        for candidate in python3.12 python3.11 python3.10 python3; do
            if command -v "$candidate" >/dev/null 2>&1; then
                PY_BIN="$(command -v "$candidate")"
                break
            fi
        done
        if [[ -z "$PY_BIN" ]]; then
            echo "[LineArt] ERROR: Neither uv nor python3 found. Install uv (brew install uv) and re-run."
            exit 1
        fi
        echo "[LineArt] Creating isolated export venv at $VENV_DIR using $PY_BIN..."
        "$PY_BIN" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
        "$VENV_DIR/bin/pip" install "numpy<2" torch coremltools
    fi
fi

echo "[LineArt] Exporting sk_model.pth -> $PKG_PATH..."
"$VENV_DIR/bin/python" "$ROOT_DIR/scripts/export_lineart.py" "$PTH_PATH" "$PKG_PATH"
