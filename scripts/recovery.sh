#!/usr/bin/env bash
# The device selects the fine-tuning backend. Simulation and deployment run on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
py="$PWD/.venv/bin/python"
stage=${1:-probe}
device=${2:-cpu}
[[ "$device" == cpu || "$device" == cuda ]] || { echo "Expected cpu or cuda"; exit 2; }
root="runs/recovery-$device${WAM_SUFFIX:-}"
workers=${WAM_WORKERS:-8}
mkdir -p runs/logs
exec > >(tee -a "runs/logs/${root##*/}.log") 2>&1
echo "=== $(date -Is)  $stage  $root ==="
case "$stage" in
    probe)
        flags=()
        if [[ -s runs/efficient-full/episodes.csv && -d runs/efficient-full/test ]]; then
            flags=(--previous runs/efficient-full)
        fi
        "$py" -m wam.pulse --out "$root" "${flags[@]}" ;;
    collect) "$py" -m wam.recovery_data --run "$root" --workers "$workers" ;;
    train) "$py" -m wam.train_recovery --run "$root" --device "$device" ;;
    control) "$py" -m wam.train_recovery --run "$root" --device "$device" --continued ;;
    pilot|test) "$py" -m wam.evaluate_recovery --run "$root" --device "$device" --split "$stage" --workers "$workers" ;;
    report) "$py" -m wam.recovery_report --run "$root" --device "$device" ;;
    *) echo "Usage: bash scripts/recovery.sh {probe|collect|train|control|pilot|test|report} {cpu|cuda}"; exit 2 ;;
esac
