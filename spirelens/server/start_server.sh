#!/usr/bin/env sh
set -eu

SERVER_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT_DIR=$(CDPATH= cd -- "$SERVER_DIR/.." && pwd)
HOST_ADDR="127.0.0.1"
PORT="47820"
VOCAB_DIR="$ROOT_DIR/vocab"
RADAR_WEIGHTS=""
POLICY_WEIGHTS=""
DEVICE="cpu"
THREADS="4"
PARENT_PID="0"
PYTHON_EXE=""
DATA_DIR="${SPIRELENS_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/SpireLens}"
NO_AUTO_INSTALL="0"

while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST_ADDR="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --vocab-dir) VOCAB_DIR="$2"; shift 2 ;;
        --radar-weights) RADAR_WEIGHTS="$2"; shift 2 ;;
        --policy-weights) POLICY_WEIGHTS="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --parent-pid) PARENT_PID="$2"; shift 2 ;;
        --python) PYTHON_EXE="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --no-auto-install) NO_AUTO_INSTALL="1"; shift 1 ;;
        *) shift ;;
    esac
done

export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

if [ -z "$RADAR_WEIGHTS" ]; then
    RADAR_WEIGHTS="$ROOT_DIR/models/RadarNet_v21_IRONCLAD.pt"
fi
# Explicit comma-separated ensembles are validated individually by the Python server.
if [ "$RADAR_WEIGHTS" = "${RADAR_WEIGHTS%%,*}" ] && [ ! -f "$RADAR_WEIGHTS" ]; then
    echo "[SL_STAGE] NO_MODELS"
    echo "[SpireLens] Missing independent RadarNet weight: $RADAR_WEIGHTS"
    exit 2
fi

strict_check() {
    "$1" -X utf8 -u -B "$SERVER_DIR/check_runtime.py" --mode ready >/dev/null 2>&1
}

RUNTIME_ROOT="$DATA_DIR/runtime"
VENV_DIR="$RUNTIME_ROOT/venv"
VENV_PY="$VENV_DIR/bin/python"

if [ -n "$PYTHON_EXE" ]; then
    if [ ! -x "$PYTHON_EXE" ] || ! strict_check "$PYTHON_EXE"; then
        echo "[SL_STAGE] BAD_EXPLICIT_PYTHON"
        exit 2
    fi
else
    # Read-only reuse: managed runtime -> legacy ~/.spirelens -> existing PATH python
    for cand in "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/venv/bin/python" "$VENV_PY" "$HOME/.spirelens/venv/bin/python" "$HOME/.spireadvisor/venv/bin/python"; do
        if [ -x "$cand" ] && strict_check "$cand"; then
            PYTHON_EXE="$cand"
            break
        fi
    done
    if [ -z "$PYTHON_EXE" ]; then
        for name in python3.11 python3.12 python3.10 python3.13 python3; do
            if command -v "$name" >/dev/null 2>&1; then
                cpath=$(command -v "$name")
                if strict_check "$cpath"; then
                    PYTHON_EXE="$cpath"
                    break
                fi
            fi
        done
    fi
    if [ -z "$PYTHON_EXE" ]; then
        if [ "$NO_AUTO_INSTALL" = "1" ]; then
            echo "[SL_STAGE] AUTO_DISABLED"
            exit 2
        fi
        BASE_PY=""
        for cand in python3.11 python3.12 python3.10 python3.13 python3; do
            if command -v "$cand" >/dev/null 2>&1; then
                cpath=$(command -v "$cand")
                if "$cpath" -X utf8 -B "$SERVER_DIR/check_runtime.py" --mode base >/dev/null 2>&1; then
                    BASE_PY="$cpath"
                    break
                fi
            fi
        done
        if [ -z "$BASE_PY" ]; then
            echo "[SL_STAGE] NO_PYTHON"
            exit 2
        fi
        echo "[SL_STAGE] CREATING_VENV"
        mkdir -p "$RUNTIME_ROOT"
        rm -rf "$VENV_DIR"
        "$BASE_PY" -X utf8 -B -m venv "$VENV_DIR" || { rm -rf "$VENV_DIR"; echo "[SL_STAGE] INSTALL_FAILED"; exit 1; }
        echo "[SL_STAGE] INSTALLING_DEPS"
        export PIP_NO_CACHE_DIR=1
        export PIP_DISABLE_PIP_VERSION_CHECK=1
        EXTRA_IDX=""
        if [ "$DEVICE" = "cpu" ]; then
            EXTRA_IDX="--extra-index-url https://download.pytorch.org/whl/cpu"
        fi
        # shellcheck disable=SC2086
        if ! "$VENV_PY" -X utf8 -u -B -m pip install --isolated --no-cache-dir --disable-pip-version-check --no-input --prefer-binary --only-binary=:all: $EXTRA_IDX -r "$SERVER_DIR/requirements.txt" || ! strict_check "$VENV_PY"; then
            rm -rf "$VENV_DIR"
            echo "[SL_STAGE] INSTALL_FAILED"
            exit 1
        fi
        PYTHON_EXE="$VENV_PY"
    fi
fi

echo "[SL_STAGE] STARTING_SERVER"
set -- -X utf8 -u -B "$SERVER_DIR/spirelens_server.py" \
    --host "$HOST_ADDR" --port "$PORT" --vocab-dir "$VOCAB_DIR" \
    --radar-weights "$RADAR_WEIGHTS" --device "$DEVICE" --threads "$THREADS"
if [ -n "$POLICY_WEIGHTS" ]; then
    set -- "$@" --policy-weights "$POLICY_WEIGHTS"
fi
if [ "$PARENT_PID" != "0" ]; then
    set -- "$@" --parent-pid "$PARENT_PID"
fi
exec "$PYTHON_EXE" "$@"
