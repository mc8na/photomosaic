#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_DIR"

PYTHON="$PROJECT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    printf '%s\n' "Photomosaic is not set up yet. Follow the Setup section in README.md first." >&2
    exit 1
fi

PORT=${PHOTOMOSAIC_PORT:-8765}
URL="http://127.0.0.1:${PORT}/"

"$PYTHON" -m photomosaic serve --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT INT TERM

if ! curl --silent --show-error --output /dev/null --retry 30 \
    --retry-connrefused --retry-delay 0 --retry-max-time 10 "$URL" 2>/dev/null; then
    printf '%s\n' "Could not reach Photomosaic at $URL. Check whether the port is available." >&2
    exit 1
fi

open "$URL"
wait "$SERVER_PID"