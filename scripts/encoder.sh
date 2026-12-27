#!/usr/bin/env bash
# All commands resolve to the project venv, regardless of the active shell.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$PWD/.venv/bin/python"
data=data/encoder-v1
run=runs/encoder-42
mkdir -p runs/logs
exec > >(tee -a "runs/logs/encoder.log") 2>&1
echo "=== $(date -Is)  stage ${1:-missing} ==="
[[ -x "$py" ]] || { echo "Missing project .venv"; exit 1; }
check_gpu() {
    "$py" -m wam.device --require-cuda
}
setup() {
    check_gpu
    # The project environment supplies PyTorch independently of rendering dependencies.
    "$py" -m pip install 'gymnasium==1.4.0' 'gymnasium-robotics==1.4.3' 'mujoco==3.3.7' 'matplotlib>=3.9,<4'
    "$py" -m pip check
    "$py" -m pip list --format=freeze > runs/logs/environment.txt
    "$py" -c 'from wam.simulator import Fetch; import matplotlib.pyplot'
    check_gpu
}
prepare() {
    bash scripts/prepare_baseline.sh "$data"
}
train() {
    check_gpu
    "$py" -m wam.train_encoder --require-cuda --train "$data/train" --validation "$data/validation" --out "$run"
}
evaluate() {
    check_gpu
    "$py" -m wam.evaluate_encoder --run "$run" --test "$data/test"
}
case "${1:-}" in
    setup) setup ;;
    data) prepare ;;
    train) train ;;
    eval) evaluate ;;
    all) setup; prepare; train; evaluate ;;
    *) echo "Usage: bash scripts/encoder.sh {setup|data|train|eval|all}"; exit 2 ;;
esac
