#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

# Automatically reuse existing virtual environment if present (does NOT create a new venv)
if [ -n "$VIRTUAL_ENV" ]; then
  echo "[ENV] Using active virtualenv: $VIRTUAL_ENV"
elif [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
  echo "[ENV] Activated existing .venv"
elif [ -f "../.venv/bin/activate" ]; then
  source ../.venv/bin/activate
  echo "[ENV] Activated parent .venv"
elif [ -f "venv/bin/activate" ]; then
  source venv/bin/activate
  echo "[ENV] Activated existing venv"
else
  echo "[ENV] Using system Python3 ($(which python3))"
fi

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 aquapure_live.py "$@"
