#!/bin/sh
# Run from a trusted checkout. Installs only the chat environment on first use.
set -eu
cd "$(dirname "$0")"
bundle=${1:-"$HOME/Downloads/vidya-data/exports/vidya-pilot-int8"}
if [ ! -f "$bundle/bundle.json" ]; then
    echo "Copy the whole vidya-pilot-int8 folder and run sh weekend.sh /absolute/path/to/vidya-pilot-int8" >&2
    exit 1
fi
envdir="$HOME/.vidya/chat-env"
if [ ! -x "$envdir/bin/python" ]; then
    "${PYTHON:-python3}" -m venv "$envdir"
fi
if [ ! -f "$envdir/.installed" ] || [ requirements-engine.txt -nt "$envdir/.installed" ] || [ requirements.txt -nt "$envdir/.installed" ]; then
    "$envdir/bin/python" -m pip install --no-cache-dir -r requirements-engine.txt
    touch "$envdir/.installed"
fi
make
if [ -n "${VIDYA_API_KEY:-}" ]; then
    echo "VIDYA_API_KEY is set. Use a fresh shell without that variable for browser chat." >&2
    exit 1
fi
exec "$envdir/bin/python" chat.py "$bundle" --device cpu --host 127.0.0.1
