#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-}
arch=${ARCH:-sm_60}
queue=normal
limit=03:00
cores=1
case "$mode" in
    cpu) slots=1; cores=20; programs=(poisson_seq poisson_omp) ;;
    mpi) slots=20; programs=(poisson_mpi poisson_hybrid) ;;
    gpu1|gpu2)
        slots=${mode#gpu}
        queue=short
        limit=00:30
        programs=("$arch/poisson_cuda")
        ;;
    *) echo "Usage: bash submit.sh cpu|mpi|gpu1|gpu2 [--dry-run]" >&2; exit 1 ;;
esac
if [[ $mode == mpi && ${COMPARE_LAYOUT:-0} == 1 ]]; then
    queue=short
    limit=00:30
    programs+=(poisson_mpi-native poisson_hybrid-native)
fi
args=(-J "poisson_$mode" -q "$queue" -W "$limit" -n "$slots"
      -R "span[hosts=1] affinity[core($cores)]")
if [[ $mode == gpu* ]]; then
    args+=(-gpu "num=$slots:mode=exclusive_process")
fi
if [[ ${2:-} == --dry-run ]]; then
    printf '%q ' bsub "${args[@]}"
    printf '\n'
    exit 0
fi
if (( $# != 1 )); then exit 1; fi
for program in "${programs[@]}"; do
    if [[ ! -x build/$program ]]; then
        echo "Missing build/$program. Run make first." >&2
        exit 1
    fi
done
command -v bsub >/dev/null
if [[ $mode == cpu ]]; then
    test -x /polusfs/lsf/openmp/launchOpenMP.py || { echo "Missing Polus OpenMP launcher" >&2; exit 1; }
else
    command -v mpiexec >/dev/null
fi
base=${RESULTS_DIR:-$PWD/results}
mkdir -p "$base"
base=$(cd "$base" && pwd)
out=$(mktemp -d "$base/${mode}_XXXXXXXX")
echo "Results: $out"
bsub "${args[@]}" -oo "$out/job.out" -eo "$out/job.err" \
    /bin/bash "$PWD/run.sh" "$mode" "$out" "$arch" | tee "$out/submitted.txt"
