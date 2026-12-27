#!/usr/bin/env bash
# Profiles share checkpoints, with separate control and calibration runs per device.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/.matplotlib"
py="$PWD/.venv/bin/python"
stage=${1:-all}
device=${2:-gpu}
profile=${3:-reference}
flags=()
case "$device" in
    cpu) flags=(--cpu-reference); workers=${WAM_WORKERS:-8} ;;
    gpu) workers=1 ;;
    *) echo "Expected cpu or gpu"; exit 2 ;;
esac
case "$profile" in
    reference|full) ;;
    *) echo "Expected reference or full"; exit 2 ;;
esac
root="runs/adaptive-$device-$profile${WAM_SUFFIX:-}"
mkdir -p runs/logs
exec > >(tee -a "runs/logs/${root##*/}.log") 2>&1
echo "=== $(date -Is)  $stage  $root ==="
calibrate() {
    "$py" -m wam.calibrate --out "$root" --profile "$profile" "${flags[@]}"
}
trials() { "$py" -m wam.adaptive_trials --run "$root" --workers "$workers"; }
score() { "$py" -m wam.adaptive_metrics --run "$root"; }
latency() { "$py" -m wam.adaptive_latency --run "$root" "$@"; }
report() { "$py" -m wam.adaptive_report --run "$root" "$@"; }
case "$stage" in
    all) calibrate; trials; score; latency; report ;;
    resume)
        [[ -s "$root/decision.json" ]] || { echo "Missing frozen decision. Use a fresh WAM_SUFFIX for a new calibration."; exit 1; }
        trials; score
        if [[ ! -s "$root/latency.json" ]]; then latency; fi
        report ;;
    calibrate) calibrate ;;
    trials) trials ;;
    score) score ;;
    latency) latency ;;
    compare) latency --paired; report --paired-only ;;
    report) report ;;
    *) echo "Usage: bash scripts/adaptive.sh {all|resume|calibrate|trials|score|latency|compare|report} {cpu|gpu} {reference|full}"; exit 2 ;;
esac
