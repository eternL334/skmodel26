#!/bin/bash
set -euo pipefail
if [[ $# != 3 || -z ${LSB_JOBID:-} ]]; then
    echo "Use bash submit.sh cpu|mpi|gpu1|gpu2 on Polus" >&2
    exit 1
fi
cd "$(dirname "$0")"
mode=$1
out=$2
arch=$3
export LC_ALL=C OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
unset TASK1_PIN_CPU TASK1_PLACEMENT GOMP_CPU_AFFINITY
mkdir -p "$out/data"
archive() {
    local status=$?
    local name=$mode
    if (( status != 0 )); then name=$mode-error; fi
    echo "$status" > "$out/data/status"
    tar -czf "$out/$name.tar.gz.tmp" -C "$out" data
    mv "$out/$name.tar.gz.tmp" "$out/$name.tar.gz"
    echo "Archive: $out/$name.tar.gz"
}
trap archive EXIT
{
    echo "job $LSB_JOBID mode $mode arch $arch"
    hostname
    g++ --version
    lscpu -p=CPU,CORE,SOCKET,NODE
    if [[ $mode == gpu* ]]; then
        nvcc --version
        nvidia-smi -L
        if [[ $mode == gpu2 ]]; then
            printf 'Job CUDA_VISIBLE_DEVICES=%s CUDA_VISIBLE_DEVICES0=%s CUDA_VISIBLE_DEVICES1=%s\n' \
                "${CUDA_VISIBLE_DEVICES-unset}" "${CUDA_VISIBLE_DEVICES0-unset}" "${CUDA_VISIBLE_DEVICES1-unset}"
            nvidia-smi --query-gpu=index,pci.bus_id,compute_mode --format=csv || true
        fi
    fi
} > "$out/data/environment.txt" 2>&1
python_cmd=python3
if ! command -v python3 >/dev/null; then python_cmd=python; fi
"$python_cmd" -u run.py "$mode" "$out/data" "$arch" 2>&1 | tee "$out/data/control.log"
