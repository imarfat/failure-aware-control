#!/usr/bin/env bash
# Both profiles freeze the encoder. The GPU profile requires CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$PWD/.venv/bin/python"
run=runs/policy-gpu
flags=()
if [[ ${2:-gpu} == cpu-reference ]]; then
    flags=(--cpu-reference)
    run=runs/policy-cpu
elif [[ ${2:-gpu} != gpu ]]; then
    echo "Expected gpu or cpu-reference"; exit 2
fi
mkdir -p runs/logs
exec > >(tee -a "runs/logs/${run##*/}.log") 2>&1
echo "=== $(date -Is)  stage ${1:-missing}  $run ==="
check() {
    [[ -f runs/encoder-42/best.pt && -d data/encoder-v1/train && -d data/encoder-v1/validation ]] ||
        { echo "Missing encoder or demonstrations. See README."; exit 1; }
    if [[ ${#flags[@]} -eq 0 ]]; then
        "$py" -m wam.device --require-cuda
    fi
}
train() {
    check
    "$py" -m wam.train_policy --out "$run" "${flags[@]}"
}
evaluate() {
    check
    "$py" -m wam.evaluate_policy --run "$run" "${flags[@]}"
}
report() {
    "$py" -m wam.policy_report --run "$run"
}
case "${1:-}" in
    train) train ;;
    eval) evaluate ;;
    report) report ;;
    all) train; evaluate; report ;;
    *) echo "Usage: bash scripts/policy.sh {train|eval|report|all} [gpu|cpu-reference]"; exit 2 ;;
esac
