#!/bin/sh
# ToneHeist installer for macOS and Linux. Run it again to update.
#   curl -LsSf https://raw.githubusercontent.com/binghin2/toneheist/main/install.sh | sh
set -eu

main() {
    if [ "$(uname -sm)" = "Darwin x86_64" ]; then
        echo "Intel Macs are not supported: some packages have no Intel build." >&2; exit 1
    fi
    if ! command -v ffmpeg >/dev/null; then
        echo "Installing ffmpeg..."
        if command -v brew >/dev/null; then brew install ffmpeg
        elif command -v apt-get >/dev/null; then sudo apt-get update && sudo apt-get install -y ffmpeg
        else echo "Install ffmpeg (on a Mac, get Homebrew from https://brew.sh first), then run this again." >&2; exit 1
        fi
    fi
    if ! command -v uv >/dev/null; then
        echo "Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$PATH"
    fi
    echo "Installing ToneHeist. This downloads several GB..."
    uv tool install --managed-python --python 3.12 --torch-backend=auto --reinstall-package toneheist \
        "toneheist[youtube] @ https://github.com/binghin2/toneheist/archive/refs/heads/main.zip"
    uv tool update-shell || true
    echo "Done. Open a new terminal and run: toneheist-app"
}

main
