#!/bin/bash
set -euo pipefail

if [ "$#" -ne 2 ] || [ -z "${LSB_JOBID:-}" ]; then
    echo "Use submit.sh to run through LSF" >&2
    exit 1
fi
mode=$1
out=$2
cd "$(dirname "$0")"
root=$PWD
export OMP_DYNAMIC=FALSE
unset TASK1_SKIP_FIELD TASK1_PIN_CPU TASK1_SPLIT_8_8

{
    hostname
    printf 'job %s\nmode %s\nhosts %s\n' "$LSB_JOBID" "$mode" "${LSB_MCPU_HOSTS:-}"
    git rev-parse HEAD 2>/dev/null || true
    echo "compare ${COMPARE_LAYOUT:-0}"
    g++ --version
    lscpu -p=CPU,CORE,SOCKET,NODE
} > "$out/environment.txt"

if [[ $mode = mpi-control || $mode = mpi-layout || $mode = mpi-profile || $mode = mpi1 ]]; then
    python_cmd=python3
    if ! command -v python3 >/dev/null; then python_cmd=python; fi
fi

if [[ $mode = mpi-layout ]]; then
    export LC_ALL=C
    printf 'page_size %s\n' "$(getconf PAGESIZE)" >> "$out/environment.txt"
    mkdir "$out/data"
    status=0
    "$python_cmd" -u mpi_layout.py "$out/data" 2>&1 | tee "$out/control.log" || status=$?
    cd "$out"
    archive=mpi-layout.tar.gz
    if (( status != 0 )); then
        archive=mpi-layout-error.tar.gz
        tail -n 40 control.log >&2
    fi
    tar -czf "$archive" --exclude='*.bin' environment.txt control.log data
    echo "Archive: $out/$archive"
    exit "$status"
fi

if [ "$mode" = mpi-control ]; then
    export LC_ALL=C
    status=0
    "$python_cmd" -u mpi_control.py "$out" 2>&1 | tee "$out/control.log" || status=$?
    cd "$out"
    shopt -s nullglob
    archive=mpi-control.tar.gz
    if (( status != 0 )); then
        archive=mpi-control-error.tar.gz
        tail -n 40 control.log >&2
    fi
    tar -czf "$archive" environment.txt control.log probe* placement*.txt timings*.txt run[1-5]
    echo "Archive: $out/$archive"
    exit "$status"
fi

cases=()
case "$mode" in
    seq)
        for m in 20 40 80; do cases+=("seq $m $m 1 1"); done
        cases+=("seq 400 600 1 1" "seq 800 1200 1 1")
        ;;
    omp)
        for t in 1 4 16; do cases+=("omp 80 80 1 $t"); done
        cases+=("seq 400 600 1 1" "seq 800 1200 1 1")
        for t in 1 2 4 8 16; do cases+=("omp 400 600 1 $t"); done
        for t in 1 4 8 16 32; do cases+=("omp 800 1200 1 $t"); done
        ;;
    mpi)
        for p in 1 2 4; do cases+=("mpi 80 80 $p 1"); done
        for p in 2 4 8 16; do cases+=("mpi 400 600 $p 1"); done
        for p in 4 8 16 32; do cases+=("mpi 800 1200 $p 1"); done
        ;;
    mpi-profile)
        cases=("mpi-profile 400 600 2 1" "mpi-profile 400 600 4 1"
               "mpi-profile 800 1200 8 1" "mpi-profile 800 1200 16 1")
        ;;
    mpi1)
        cases=("mpi 800 1200 1 1" "seq 800 1200 1 1")
        ;;
    hybrid)
        for p in 1 2; do cases+=("hybrid 80 80 $p 4"); done
        for t in 1 2 4 8; do cases+=("hybrid 400 600 2 $t" "hybrid 800 1200 4 $t"); done
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 1 ;;
esac

if [[ ${COMPARE_LAYOUT:-0} == 1 && ( $mode == mpi || $mode == hybrid ) ]]; then
    both=()
    for item in "${cases[@]}"; do
        both+=("$item" "$mode-native ${item#* }")
    done
    cases=("${both[@]}")
fi

run_case() {
    local binary=$1 m=$2 n=$3 p=$4 t=$5 mpi=0
    local prefix="$out/run$trial/${m}x${n}_${binary}_p${p}_t${t}"
    local program="$root/build/poisson_$binary"
    local setting=(OMP_NUM_THREADS="$t" OMP_DYNAMIC=FALSE TASK1_PLACEMENT="$prefix")
    if (( trial > 1 )) || { (( m > 80 )) && [ "$mode" != seq ]; }; then
        setting+=(TASK1_SKIP_FIELD=1)
    fi
    local pin=0
    case "$mode:$t" in
        seq:1|omp:1|mpi1:1) pin=1 ;;
    esac
    if [[ $mode == mpi && ${COMPARE_LAYOUT:-0} == 1 ]]; then
        setting+=(TASK1_PIN_CPU=lowest)
    fi
    if (( pin )); then
        setting+=(TASK1_PIN_CPU="${control_cpu:-first}")
    fi
    export OMP_NUM_THREADS=$t
    echo "Run $trial: $binary ${m}x${n}, P=$p T=$t"
    if [ "$mode" = seq ] || [ "$mode" = omp ]; then
        /polusfs/lsf/openmp/launchOpenMP.py /usr/bin/env "${setting[@]}" "$program" \
            "$m" "$n" 1e-8 "$prefix" > "${prefix}_summary.txt"
    else
        if [[ $binary != seq ]]; then mpi=1; fi
        mpiexec -n "$p" env "${setting[@]}" "$program" \
            "$m" "$n" 1e-8 "$prefix" > "${prefix}_summary.txt"
    fi
    if ! awk -v t="$t" -v p="$p" -v mpi="$mpi" '
        $1 == "threads" { threads = $2 }
        $1 == "threads_min" { lo = $2 }
        $1 == "threads_max" { hi = $2 }
        $1 == "processes" { ranks = $2 }
        $1 == "converged" { converged = $2 }
        END { exit !(converged == 1 && (mpi ? (ranks == p && lo == t && hi == t) : threads == t)) }
    ' "${prefix}_summary.txt"; then
        echo "Unexpected solver result in ${prefix}_summary.txt" >&2
        exit 1
    fi
    if (( pin )); then
        local host cpu
        read -r host cpu <<< "$(awk 'NR == 2 && $4 == $5 {print $1, $4}' "${prefix}_rank0_placement.txt")"
        if [[ -z $cpu || $cpu != "${control_cpu:-$cpu}" || $host != "${control_host:-$host}" ]]; then
            echo "One-thread control changed host or CPU in ${prefix}_rank0_placement.txt" >&2
            exit 1
        fi
        control_host=$host
        control_cpu=$cpu
    fi
}

count=${#cases[@]}
for trial in 1 2 3 4 5; do
    mkdir "$out/run$trial"
    for ((i=0; i<count; ++i)); do
        index=$(( (trial-1 + (trial%2 == 1 ? i : count-i)) % count ))
        read -r binary m n p t <<< "${cases[index]}"
        run_case "$binary" "$m" "$n" "$p" "$t"
    done
done

export LC_ALL=C
echo 'version M N processes threads min_seconds median_seconds max_seconds' > "$out/timings.txt"
for config in "${cases[@]}"; do
    read -r binary m n p t <<< "$config"
    awk '$1 == "seconds" {print $2}' "$out"/run[1-5]/"${m}x${n}_${binary}_p${p}_t${t}_summary.txt" |
        sort -g | awk -v config="$config" '
            {time[NR] = $1}
            END {if (NR != 5) exit 1; print config, time[1], time[3], time[5]}
        ' >> "$out/timings.txt"
done

if [ "$mode" = omp ]; then
    awk '
        BEGIN { print "M N threads speedup_vs_seq_same_node speedup_vs_omp1" }
        $2 < 400 || FNR == 1 {next}
        NR == FNR {
            if ($1 == "seq") seq[$2] = $7
            if ($1 == "omp" && $5 == 1) one[$2] = $7
            next
        }
        $1 == "omp" { print $2, $3, $5, seq[$2]/$7, one[$2]/$7 }
    ' "$out/timings.txt" "$out/timings.txt" > "$out/openmp_speedup.txt"
fi

if [[ $mode = mpi-profile || ( $mode = mpi1 && -f report/measurements.json ) ]]; then
    if [[ $mode = mpi-profile ]]; then
        "$python_cmd" mpi_phase_summary.py "$out" | tee "$out/phase_summary.txt"
        tar -czf "$out/mpi-phases.tar.gz" -C "$out" environment.txt timings.txt phase_summary.txt rank_phases.txt run{1..5}
    else
        "$python_cmd" mpi1_compare.py "$out" report/measurements.json | tee "$out/mpi1_comparison.txt"
    fi
fi
