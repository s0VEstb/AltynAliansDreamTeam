#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

if [ "${1:-}" = "--offline" ]; then
  export ALTYN_OFFLINE_MODE=true
  export ALTYN_USE_LLM=false
fi

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
