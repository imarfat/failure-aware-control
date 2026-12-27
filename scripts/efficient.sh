#!/usr/bin/env bash
# Separate validation and evaluation keep threshold selection independent of the test set.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
py="$PWD/.venv/bin/python"
stage=${1:-pilot}
profile=full
if [[ "$stage" == pilot ]]; then profile=pilot; fi
root="runs/efficient-$profile${WAM_SUFFIX:-}"
mkdir -p runs/logs
exec > >(tee -a "runs/logs/${root##*/}.log") 2>&1
echo "=== $(date -Is)  $stage  $root ==="
case "$stage" in
    pilot|validate) "$py" -m wam.efficient_validate --profile "$profile" --out "$root" ;;
    trials) "$py" -m wam.efficient_trials --run "$root" --workers "${WAM_WORKERS:-8}" ;;
    report) "$py" -m wam.efficient_report --run "$root" ;;
    *) echo "Usage: bash scripts/efficient.sh {pilot|validate|trials|report}"; exit 2 ;;
esac
