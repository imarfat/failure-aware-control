#!/usr/bin/env bash
# CPU simulation, training and matched serial deployment timing.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
py="$PWD/.venv/bin/python"
stage=${1:-diagnosis}
root="runs/robust-cpu${WAM_SUFFIX:-}"
control="runs/robust-expert${WAM_SUFFIX:-}"
sync="runs/robust-sync${WAM_SUFFIX:-}"
workers=${WAM_WORKERS:-8}
mkdir -p runs/logs
exec > >(tee -a "runs/logs/${root##*/}.log") 2>&1
echo "=== $(date -Is)  $stage  $root ==="
fit_policy() {
    local dir=$1 round=$2 variant=$3
    shift 3
    "$py" -m wam.train_robust --root "$dir" --round "$round" --variant "$variant" "$@"
}
aggregate_round() {
    local dir=$1 round=$2
    shift 2
    "$py" -m wam.aggregate --root "$dir" --round "$round" --workers "$workers" "$@"
    fit_policy "$dir" "$round" aligned
}
validation() {
    local dir=$1 tag=$2
    shift 2
    "$py" -m wam.robust_trials --root "$dir" --workers "$workers" --tag "$tag" "$@"
}
case "$stage" in
    diagnosis)
        "$py" -m wam.robust_diagnosis --root "$root" expert
        "$py" -m wam.robust_diagnosis --root "$root" --workers "$workers" diagnose ;;
    first)
        aggregate_round "$root" 1
        fit_policy "$root" 1 world --seeds 42
        validation "$root" v1 parent/0/parent/1/42 world/1/world/1/42 aligned/1/aligned/1/42 ;;
    aggregate)
        aggregate_round "$root" 2
        validation "$root" v2 aligned/2/aligned/1/42 chunk/2/aligned/4/42
        aggregate_round "$root" 3
        validation "$root" v3 aligned/3/aligned/1/all ;;
    controls)
        aggregate_round "$sync" 1 --sync
        validation "$sync" v1 aligned/1/aligned/1/42
        for i in 1 2 3; do aggregate_round "$control" "$i" --expert-only; done
        validation "$control" v3 aligned/3/aligned/1/all ;;
    history)
        for i in 1 2 3; do fit_policy "$root" "$i" history; done
        validation "$root" memory history/3/history/1/all
        "$py" -m wam.robust_history --root "$root" ;;
    adaptive)
        validation "$root" cadence dense/3/aligned/dense/42 two/3/aligned/2/42 four/3/aligned/4/42 eight/3/aligned/8/42 hdense/3/history/dense/42
        validation "$root" adaptive burst/3/aligned/burst/all four/3/aligned/4/all two/3/aligned/2/all
        "$py" -m wam.robust_latency --root "$root" --pilot ;;
    test)
        "$py" -m wam.robust_test --root "$root" --workers "$workers"
        "$py" -m wam.robust_latency --root "$root" ;;
    report) "$py" -m wam.robust_report --root "$root" ;;
    *) echo "Usage: bash scripts/robust.sh {diagnosis|first|aggregate|controls|history|adaptive|test|report}"; exit 2 ;;
esac
