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
PORT=$("$PYTHON" -c '
import socket
import sys

requested = int(sys.argv[1])
with socket.socket() as listener:
    try:
        listener.bind(("127.0.0.1", requested))
    except OSError:
        listener.bind(("127.0.0.1", 0))
    print(listener.getsockname()[1])
' "$PORT")
URL="http://127.0.0.1:${PORT}/"

"$PYTHON" -m photomosaic serve --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!
OPEN_PID=
cleanup() {
    if [ -n "$OPEN_PID" ]; then
        kill "$OPEN_PID" 2>/dev/null || true
        wait "$OPEN_PID" 2>/dev/null || true
    fi
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! curl --silent --show-error --output /dev/null --retry 30 \
    --retry-connrefused --retry-delay 0 --retry-max-time 10 "$URL" 2>/dev/null; then
    printf '%s\n' "Could not reach Photomosaic at $URL. Check whether the port is available." >&2
    exit 1
fi

if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    printf '%s\n' "Photomosaic did not start. Check the Terminal output for details." >&2
    exit 1
fi

printf 'Photomosaic is running at %s\n' "$URL"
open -W "$URL" &
OPEN_PID=$!
while kill -0 "$SERVER_PID" 2>/dev/null && kill -0 "$OPEN_PID" 2>/dev/null; do
    sleep 1
done

if kill -0 "$OPEN_PID" 2>/dev/null; then
    kill "$OPEN_PID" 2>/dev/null || true
    wait "$OPEN_PID" 2>/dev/null || true
else
    wait "$OPEN_PID" 2>/dev/null || true
fi
OPEN_PID=

if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    wait "$SERVER_PID"
fi