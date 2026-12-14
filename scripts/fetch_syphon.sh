#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT_DIR/Frameworks/Syphon.framework"

if [[ -f "$DEST/Syphon" ]] && file "$DEST/Syphon" | grep -q "arm64"; then
    echo "[Syphon] Found existing arm64-compatible Frameworks/Syphon.framework."
    exit 0
fi

mkdir -p "$ROOT_DIR/Frameworks"
rm -rf "$DEST"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OBS_FW="/Applications/OBS.app/Contents/Frameworks/Syphon.framework"
if [[ -f "$OBS_FW/Syphon" ]] && file "$OBS_FW/Syphon" | grep -q "arm64"; then
    echo "[Syphon] Copying arm64 Syphon.framework from local OBS.app..."
    ditto "$OBS_FW" "$DEST"
    exit 0
fi

echo "[Syphon] Querying latest arm64 macOS release from obsproject/obs-deps..."
TAR_URL="$(curl -fsSL "https://api.github.com/repos/obsproject/obs-deps/releases/latest" \
    | python3 -c 'import sys, json; assets = json.load(sys.stdin).get("assets", []); urls = [a["browser_download_url"] for a in assets if "macos-deps" in a["name"] and "arm64" in a["name"] and a["name"].endswith(".tar.xz") and "qt" not in a["name"].lower() and "dsym" not in a["name"].lower()]; print(urls[0] if urls else "")' \
    || true)"

if [[ -n "$TAR_URL" ]]; then
    echo "[Syphon] Downloading $TAR_URL..."
    curl -fL "$TAR_URL" -o "$TMP_DIR/obs-deps-arm64.tar.xz"
    mkdir -p "$TMP_DIR/extracted"
    tar -xf "$TMP_DIR/obs-deps-arm64.tar.xz" -C "$TMP_DIR/extracted"
    FOUND_FW="$(find "$TMP_DIR/extracted" -maxdepth 5 -name "Syphon.framework" -type d | head -n 1 || true)"
    if [[ -n "$FOUND_FW" ]] && file "$FOUND_FW/Syphon" | grep -q "arm64"; then
        ditto "$FOUND_FW" "$DEST"
        echo "[Syphon] Installed universal/arm64 Syphon.framework -> $DEST"
        exit 0
    fi
fi

echo "[Syphon] WARNING: Could not fetch arm64 Syphon.framework automatically."
exit 1
