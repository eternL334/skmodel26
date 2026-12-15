#!/bin/bash
set -euo pipefail

rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${PMI_RANK:-}}}}
visible=${CUDA_VISIBLE_DEVICES-unset}
if [[ $rank == 0 || $rank == 1 ]]; then
    if [[ -z ${CUDA_VISIBLE_DEVICES+x} ]]; then
        key=CUDA_VISIBLE_DEVICES$rank
        export CUDA_VISIBLE_DEVICES=${!key-$rank}
    fi
    if [[ $CUDA_VISIBLE_DEVICES =~ ^([^,]+),([^,]+)$ ]]; then
        export CUDA_VISIBLE_DEVICES=${BASH_REMATCH[rank+1]}
    fi
fi
printf 'GPU rank=%s CUDA_VISIBLE_DEVICES=%s -> %s\n' "${rank:-unknown}" "$visible" "${CUDA_VISIBLE_DEVICES-unset}"
exec "$@"
