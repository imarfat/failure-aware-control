# Failure-Aware WAM for Robotic Manipulation

**Simulation study of action chunking, motion prediction and adaptive replanning in FetchPush.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-4285F4)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml/badge.svg)](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml)

[Architecture](#how-adaptive-4-works) · [Technical Report](docs/failure-aware-wam.tex) · [Experiments & Reproduction](docs/experiments.md)

A visual policy controls a simulated Fetch arm using a fixed overhead RGB camera, exact gripper coordinates and a target position. “WAM” is project shorthand for a separately trained imitation policy and action-conditioned state predictor. The adaptive controller checks for motion prediction errors. A predictable failure can go undetected.

**Fixed-2 achieved 270/300 disturbed final holds at 22.34 ms of CPU inference per episode. Adaptive-4 achieved 266/300 at 24.21 ms.** The paired difference was −1.3 percentage points with a 95% interval of [−6.3, 3.3]. Continuous control with longer history achieved 290/300 without a forward model.

| Adaptive-4 holds, Fixed-2 fails | Fixed-2 holds, Adaptive-4 fails |
| :---: | :---: |
| ![Selected gain](docs/robust-cpu/pulse-gain.gif) | ![Selected loss](docs/robust-cpu/pulse-loss.gif) |

Both replays use reset 22003 with the same force pulse, fits 42 and 44 respectively. Selection favored opposite outcomes and timely alarms. Across all paired pulse trials Adaptive-4 gained 24 holds and lost 28 against Fixed-2. Fixed-4 also held in the selected gain case.

## How Adaptive-4 works

1. Estimate block xy from a 64 × 64 RGB image with the arm hidden. Combine it with gripper xyz and the previous state.
2. Predict eight Cartesian commands in the goal-aligned frame. Rotate them back into world coordinates.
3. Forecast the first three steps with one recursive predictor. Check the observed block position against the forecast at ages one through three.
4. Renew after four commands or interrupt earlier on a residual alarm. An alarm suspends forecasting for eight ticks of continuous replanning, including the alarm tick. Normal planning and forecasting then resume.

Adaptive-4 runs at 25 Hz and uses 172,255 parameters across the encoder (145,602), policy (21,272) and forward model (5,381). The [earlier three-model reference](docs/architecture.pdf) uses 183,017. The longer-history policy adds 640 parameters to the short-history policy.

![Predicted and observed trajectories](docs/dynamics-cpu/trajectories.png)

*Predicted and observed block trajectories under nominal execution, lateral displacement and actuation loss.*

## Benchmark results

Evaluation across 100 held-out simulator starts and three training seeds, using a lateral force pulse of 50 N for 40 ms.

Success requires the block to stay on the table throughout and remain within 30 mm of the target for the final five observations of a 50-command episode.

### Policy training

Three imitation learning approaches are compared under identical evaluation conditions.

- **Initial corrective imitation:** A behavioural cloning policy fine-tuned using expert corrections collected from failed manipulation attempts.
- **Expert-only imitation:** A goal-aligned policy trained exclusively on expert demonstrations, including responses to physical disturbances.
- **Iterative corrective imitation:** A goal-aligned policy trained through three rounds of expert supervision on states encountered during its own execution, while retaining clean demonstrations.

An extended-history variant incorporates additional motion information from previous observations to investigate whether temporal context improves recovery.

### Execution strategies

- **Continuous:** Generate a new action sequence after every command.
- **Fixed-N:** Execute N commands before generating a new sequence.
- **Adaptive-N:** Execute up to N commands, interrupting the sequence when the observed block position deviates sufficiently from the predicted trajectory.

The fixed and adaptive schedules use identical short-history weights. Adaptive-8 checks ages two through seven and resumes a normal plan after an alarm. The adaptive comparison changes several settings at once.

| Controller | Clean success | Disturbed success | CPU inference |
|---|---:|---:|---:|
| Initial corrective imitation | 54.7% | 40.0% | 21.12 ms |
| Expert-only imitation | **99.7%** | 93.3% | 27.65 ms |
| Iterative imitation, continuous | 99.3% | 94.0% | 27.13 ms |
| Iterative imitation, extended history | 98.0% | **96.7%** | 28.10 ms |
| Fixed-8 | 89.0% | 26.3% | **6.30 ms** |
| Fixed-4 | 94.3% | 70.3% | 11.68 ms |
| Fixed-2 | 98.7% | 90.0% | 22.34 ms |
| Adaptive-8 | 91.0% | 42.3% | 23.17 ms |
| Adaptive-4 | 97.3% | 88.7% | 24.21 ms |

The first four configurations use continuous replanning. Inference times are serial CPU replay means for the first 12 resets across three fits, excluding rendering, physics and robot communication.

**Disturbed success and alarms are separate outcomes.** Adaptive-4 raised an alarm within the four-observation window in 197/300 trials. Of its 266 final holds, 181 coincided with a timely alarm and 67 had no alarm at any point. These observations cannot establish which successes an alarm caused.

![Manipulation success and computational cost](docs/robust-cpu/benchmark.png)

### Perception and prediction

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| Localization within 10 mm | 99.51% |
| Clean forecast error on CPU-generated trajectories, CPU / GPU fits | 4.315 / 4.363 mm |
| Clean forecast error on GPU-generated trajectories, CPU / GPU fits | 3.800 / 3.854 mm |
| Historical CPU ensemble forecast latency | 1.00 ms |

The [corrected comparison](docs/experiments.md#matched-forward-model-comparison) evaluates both ensembles on identical archived trajectories within each row, using one CPU thread. The two archives contain different executions.

The change from the prior policy to continuous iterative imitation combined new coordinates, data and training choices. Its disturbed success advantage over matched expert-only training was 0.7 points [−2.7, 4.3]. The individual contributions remain uncertain.

Full experimental methodology, ablations and confidence intervals are available in the [experiment guide](docs/experiments.md).

## Getting started

Use Python 3.12 and Linux with Mesa EGL. Git includes summaries and replay illustrations. Raw trajectories and weights are external to Git. CPU tests run without them. The full training workflow requires CUDA and a fresh workspace. See the [environment instructions](docs/experiments.md#runtime-environment).

```bash
git clone https://github.com/imarfat/failure-aware-wam.git
cd failure-aware-wam

python3.12 -m venv .venv
source .venv/bin/activate
```

For CPU tests, install the following dependencies. For full training, substitute a compatible CUDA build of PyTorch in the first command.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'

export MUJOCO_GL=egl
export LIBGL_ALWAYS_SOFTWARE=1

python -m pytest -q
```

### Training

Generate demonstrations and train the visual encoder, action policies and forward dynamics models.

```bash
bash scripts/encoder.sh all
bash scripts/policy.sh all
bash scripts/dynamics.sh all
```

### Reference adaptive controller

```bash
bash scripts/adaptive.sh all cpu full
```

### Robust policy benchmark

The [reproduction guide](docs/experiments.md#reproducing-the-optimization-experiments) covers corrective demonstration collection, iterative policy training, temporal representations and matched evaluation of the final controllers.

## Limitations

- Evaluation is restricted to simulated planar pushing.
- Visual occlusion can degrade state estimation.
- Forward models can inherit shared perception errors.
- The independent benefit of iterative corrective imitation over expert-only training remains statistically uncertain.
- Adaptive-4 cost 8.4% more than Fixed-2, outside the 5% cost tolerance. No adaptive advantage was demonstrated.

## License

This project is released under the [MIT License](LICENSE).
