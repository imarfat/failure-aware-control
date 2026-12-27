#!/usr/bin/env bash
# Paths resolve from the project root. CPU execution requires the cpu-reference profile.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$PWD/.venv/bin/python"
flags=()
case "${2:-gpu}" in
    cpu-reference) run=runs/dynamics-cpu; flags=(--cpu-reference) ;;
    gpu) run=runs/dynamics-gpu ;;
    *) echo "Use gpu or cpu-reference"; exit 2 ;;
esac
mkdir -p runs/logs
exec > >(tee -a "runs/logs/${run##*/}.log") 2>&1
echo "=== $(date -Is)  stage ${1:-missing}  $run ==="
train() { "$py" -m wam.train_dynamics --out "$run" "${flags[@]}"; }
trials() { "$py" -m wam.dynamics_trials --run "$run" "${flags[@]}"; }
evaluate() { "$py" -m wam.evaluate_dynamics --run "$run" "${flags[@]}"; }
report() { "$py" -m wam.dynamics_report --run "$run"; }
case "${1:-}" in
    all) train; trials; evaluate; report ;;
    train) train ;;
    trials) trials ;;
    eval) evaluate ;;
    report) report ;;
    *) echo "Usage: bash scripts/dynamics.sh {all|train|trials|eval|report} [gpu|cpu-reference]"; exit 2 ;;
esac
