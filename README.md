# Failure-Aware WAM for Robotic Manipulation

**Predictive robotic control with execution monitoring and adaptive replanning.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-4285F4)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml/badge.svg)](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml)

[Architecture](docs/architecture.md) · [Technical Report](docs/failure-aware-wam.tex) · [Experiments & Reproduction](docs/experiments.md)

A lightweight World-Action Model (WAM)-inspired framework for simulated robotic manipulation in MuJoCo. It combines visual perception, imitation learning and action-conditioned motion prediction to detect execution inconsistencies and adapt replanning frequency.

The primary controller, **Sparse Adaptive-4**, achieves **92.0% manipulation success under physical disturbances** across two held-out evaluations of 300 trials each. In the independent replication, it achieves 95.0% clean (undisturbed) success while using approximately **8% less CPU inference time than Fixed-2** and **27% less than continuous replanning**.

| Successful adaptive execution | Failed adaptive execution |
| :---: | :---: |
| ![Successful adaptive execution](docs/sparse-adaptive-4/pulse-gain.gif) | ![Failed adaptive execution](docs/sparse-adaptive-4/pulse-loss.gif) |

*Selected replays compare Fixed-2 (left) and Sparse Adaptive-4 (right) under a 50 N lateral pulse, using replication resets 26003 and 26007 and policy seeds 43 and 42, respectively.*

## Architecture

```mermaid
flowchart LR
    A[RGB Observation] --> B[Visual Encoder]
    B --> C[State Representation]
    G[Gripper State and Goal] --> C
    C --> D[Action Policy]
    C --> E[Forward Model]
    D -->|Action Sequence| E
    D --> F[Action Queue]
    E --> H[Residual Monitor]
    C --> H
    H -->|Interrupt| D
    H -->|Continue| F
    F --> I[Robot Execution]
    I --> A
```

| Component | Description | Parameters |
|---|---|---:|
| Visual encoder | RGB-based block localization | 145,602 |
| Action policy | Eight-step Cartesian action prediction | 21,272 |
| Forward dynamics model | Action-conditioned recursive prediction | 5,381 |
| **Total** | | **172,255** |

The controller operates at 25 Hz using a fixed overhead 64 × 64 RGB camera, gripper coordinates and a target position. The policy predicts eight commands, while the forward model forecasts motion up to three steps ahead. Sparse Adaptive-4 executes at most four commands per plan and checks prediction residuals after commands one and three. An alarm triggers eight ticks of continuous replanning, including the alarm tick, before normal monitoring resumes.

The policy and forward model are trained separately. Ground-truth block coordinates are not supplied to the learned controller during inference.

![Predicted and observed trajectories](docs/dynamics-cpu/trajectories.png)

*Reference ensemble forecasts under nominal execution, lateral displacement and actuation loss.*

## Benchmark results

Independent replication across 100 held-out simulator starts and three policy training seeds, with 300 episodes per controller and condition. Disturbed trials apply a 50 N lateral force pulse for 40 ms. Success requires the block to stay on the table and finish within 30 mm of the target for the final five observations of a 50-command episode.

| Controller | Clean success | Disturbed success | CPU inference |
|---|---:|---:|---:|
| **Failure-Aware WAM (Sparse Adaptive-4)** | 95.0% | 92.0% | 27.91 ms |
| Fixed-2 | 96.0% | 91.7% | 30.32 ms |
| Continuous | 99.0% | 94.0% | 38.28 ms |
| Clock-based baseline | 96.7% | 91.0% | 27.93 ms |

All controllers share the same frozen action policy. Fixed-2 replans every two commands, continuous replans every command, and the clock-based baseline increases replanning frequency during the known possible disturbance window without detecting the disturbance. CPU inference is measured per disturbed episode, excluding rendering, physics and robot communication.

The inference saving over Fixed-2 replicated across both evaluations. The replication success difference was +0.3 percentage points (paired 95% confidence interval −3.3 to +4.0); neither superiority nor equivalence in success has been established.

### Perception and prediction

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| Localization within 10 mm | 99.51% |
| Mean eight-step prediction error | 4.31 mm |
| Prediction error reduction over stationary baseline | 65.6% |

Localization is measured on held-out clean images. Prediction metrics refer to the CPU reference three-model ensemble on nominal trajectories, not the single predictor used by Sparse Adaptive-4.

See the [experiment guide](docs/experiments.md) for historical benchmarks, policy training, detector analysis, ablations and statistical methodology.

## Getting started

Requires Python 3.12, Linux with Mesa EGL and PyTorch. The full training workflow requires a CUDA-compatible NVIDIA GPU.

```bash
git clone https://github.com/imarfat/failure-aware-wam.git
cd failure-aware-wam
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'

export MUJOCO_GL=egl
export LIBGL_ALWAYS_SOFTWARE=1
python -m pytest -q
```

For GPU training, install a compatible CUDA-enabled PyTorch build instead. CPU tests do not require pretrained checkpoints.

### Training and evaluation

```bash
bash scripts/encoder.sh all
bash scripts/policy.sh all
bash scripts/dynamics.sh all
```

These commands train the initial encoder, policies and forward dynamics models. Follow the [reproduction workflow](docs/experiments.md#reproducing-the-optimization-experiments) for the final policies and the [frozen-policy compute comparison](docs/experiments.md#frozen-policy-compute-comparison) for sparse adaptive calibration and evaluation.

Experimental summaries, plots and selected replays are included. Raw datasets, complete trajectories and trained weights are not currently distributed.

## Limitations

- Evaluation is restricted to simulated planar pushing with a fixed camera and exact gripper and goal inputs. Physical hardware and unfamiliar tasks remain untested.
- Visual occlusion and shared perception errors can degrade motion prediction. Prediction residuals detect unexpected motion but are weak predictors of eventual task failure.
- Sparse adaptive control reduces measured inference cost relative to Fixed-2 and continuous replanning, but a success-rate advantage at comparable cost remains unproven.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and experimental reporting guidelines.

## License

Released under the [MIT License](LICENSE).
