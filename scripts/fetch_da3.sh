#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/Models"
DA3_DIR="$MODEL_DIR/da3_small"
PKG_PATH="$MODEL_DIR/DepthAnythingV3_small_504x280.mlpackage"
VENV_DIR="$ROOT_DIR/.venv-export"

DA3_COMMIT="3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
EXPECTED_CFG_SHA="a486e29e82b7ab4a7d4cefc1ea4526cfe2ae438a572c8ca98917cfbcde7447d2"
EXPECTED_WT_SHA="364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"

if [[ -d "$PKG_PATH" && -f "$PKG_PATH/Manifest.json" ]]; then
    echo "[DA3] Found cached $PKG_PATH"
    exit 0
fi

mkdir -p "$DA3_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ ! -f "$DA3_DIR/config.json" ]] || [[ "$(shasum -a 256 "$DA3_DIR/config.json" | awk '{print $1}')" != "$EXPECTED_CFG_SHA" ]]; then
    echo "[DA3] Downloading Apache-2.0 DA3-SMALL config.json..."
    curl -fL --progress-bar "https://huggingface.co/depth-anything/DA3-SMALL/resolve/main/config.json" -o "$DA3_DIR/config.json.tmp"
    mv "$DA3_DIR/config.json.tmp" "$DA3_DIR/config.json"
fi

if [[ ! -f "$DA3_DIR/model.safetensors" ]] || [[ "$(shasum -a 256 "$DA3_DIR/model.safetensors" | awk '{print $1}')" != "$EXPECTED_WT_SHA" ]]; then
    echo "[DA3] Downloading Apache-2.0 DA3-SMALL model.safetensors (131 MB)..."
    curl -fL --progress-bar "https://huggingface.co/depth-anything/DA3-SMALL/resolve/main/model.safetensors" -o "$DA3_DIR/model.safetensors.tmp"
    mv "$DA3_DIR/model.safetensors.tmp" "$DA3_DIR/model.safetensors"
fi

if [[ "$(shasum -a 256 "$DA3_DIR/model.safetensors" | awk '{print $1}')" != "$EXPECTED_WT_SHA" ]]; then
    echo "[DA3] ERROR: model.safetensors SHA-256 verification failed!" >&2
    exit 1
fi

install_pkgs() {
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$VENV_DIR/bin/python" "$@"
    else
        "$VENV_DIR/bin/pip" install "$@"
    fi
}

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    DEPS=("numpy<2" "torch" "coremltools>=8.0" "safetensors" "einops" "omegaconf" "addict" "pillow")
    if command -v uv >/dev/null 2>&1; then
        echo "[DA3] Provisioning isolated Python 3.12 export venv via uv..."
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
            echo "[DA3] ERROR: Neither uv nor python3 found. Install uv (brew install uv) and re-run."
            exit 1
        fi
        "$PY_BIN" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
        "$VENV_DIR/bin/pip" install "${DEPS[@]}"
    fi
else
    "$VENV_DIR/bin/python" -c "import safetensors, einops, omegaconf, addict, PIL" 2>/dev/null \
        || install_pkgs safetensors einops omegaconf addict pillow
fi

echo "[DA3] Fetching ByteDance-Seed/Depth-Anything-3 @ ${DA3_COMMIT:0:12}..."
git init -q "$TMP_DIR/Depth-Anything-3"
git -C "$TMP_DIR/Depth-Anything-3" remote add origin https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C "$TMP_DIR/Depth-Anything-3" fetch -q --depth 1 origin "$DA3_COMMIT"
git -C "$TMP_DIR/Depth-Anything-3" checkout -q FETCH_HEAD

echo "[DA3] Exporting native 16:9 504x280 CoreML MLProgram -> $PKG_PATH..."
"$VENV_DIR/bin/python" "$ROOT_DIR/scripts/export_da3.py" \
    --da3-src "$TMP_DIR/Depth-Anything-3/src" \
    --weights "$DA3_DIR/model.safetensors" \
    --out "$PKG_PATH" \
    --width 504 \
    --height 280 \
    --deploy-target macos14
