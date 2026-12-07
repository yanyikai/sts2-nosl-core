#!/bin/sh
set -eu
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PY="${PYTHON3:-python3}"
exec "$PY" -B "$SCRIPT_DIR/advisor_server.py" "$@"
