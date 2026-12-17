#!/usr/bin/env bash
# Explicit device selection. One distributed worker per requested physical card.
set -euo pipefail

if [[ $# -lt 1 || ! $1 =~ ^[0-7](,[0-7])*$ ]]; then
    echo "Usage: scripts/train-212.sh CARD[,CARD...] [training options]" >&2
    exit 2
fi
cards=$1
shift
IFS=, read -ra ids <<< "$cards"
declare -A seen=()
for id in "${ids[@]}"; do
    if [[ -n ${seen[$id]:-} ]]; then
        echo "Duplicate card $id" >&2
        exit 2
    fi
    seen[$id]=1
done
workers=${#ids[@]}
if (( workers == 1 )); then
    exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-212.sh" "$cards" \
        python -m mjwarp_ascend.training.cli "$@"
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
docker exec --workdir "$repo" --env "ASCEND_RT_VISIBLE_DEVICES=$cards" \
    --env HCCL_NPU_SOCKET_PORT_RANGE=auto --env HCCL_HOST_SOCKET_PORT_RANGE=auto \
    --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
    --env PYTHONDONTWRITEBYTECODE=1 jpl_drive bash -ec '
        source /usr/local/Ascend/cann/set_env.sh
        export PATH="$PWD/.venv/bin:$PATH"
        export TRITON_CACHE_DIR="$PWD/.checks/triton-v3"
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        workers=$1
        shift
        exec .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node="$workers" \
            --module mjwarp_ascend.training.cli "$@"
    ' mjwarp-ascend "$workers" "$@"
