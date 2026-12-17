#!/usr/bin/env bash
# Run in the existing Ascend container with an explicit physical card.
set -euo pipefail

if [[ $# -lt 2 || ! $1 =~ ^[0-7]$ ]]; then
    echo 'Usage: scripts/run-212.sh CARD COMMAND [ARG ...]' >&2
    exit 2
fi

card=$1
shift
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
docker exec --workdir "$repo" --env "ASCEND_RT_VISIBLE_DEVICES=$card" \
    --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
    --env PYTHONDONTWRITEBYTECODE=1 --env MJW_TEST_DEVICE=npu:0 \
    jpl_drive bash -ec '
        source /usr/local/Ascend/cann/set_env.sh
        test -x .venv/bin/python || { echo "Missing .venv, see docs/operations.md" >&2; exit 1; }
        export PATH="$PWD/.venv/bin:$PATH"
        export TRITON_CACHE_DIR="$PWD/.checks/triton-v3"
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        exec "$@"
    ' mjwarp-ascend "$@"
