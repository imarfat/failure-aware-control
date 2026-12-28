# Failure-Aware WAM for Robotic Manipulation

**Predictive robotic control with execution monitoring and adaptive replanning.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-4285F4)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml/badge.svg)](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml)

[Architecture](docs/architecture.md) · [Technical Report](docs/failure-aware-wam.tex) · [Experiments & Reproduction](docs/experiments.md)

A lightweight robotic manipulation framework integrating visual perception, imitation learning, action-conditioned motion prediction and adaptive control.

The system autonomously controls a simulated Fetch robotic arm in MuJoCo using RGB observations, gripper coordinates and a target position. A learned forward model predicts the consequences of planned actions, enabling the controller to identify inconsistencies during execution and dynamically adjust its replanning frequency.

The framework uses a World-Action Model (WAM)-inspired architecture, combining a separately trained action policy and forward dynamics model through a shared state representation. Its primary controller, **Sparse Adaptive-4**, monitors predicted motion at selected control ticks and replans when execution deviates from expectations.

Sparse Adaptive-4 achieved **92.0% disturbed manipulation success in two held-out evaluations**. In the independent replication, it achieved 95.0% clean success while using approximately **8% less CPU inference time than Fixed-2 and 27% less than continuous replanning**. The success differences against these baselines remain statistically inconclusive.

| Successful adaptive execution | Failed adaptive execution |
| :---: | :---: |
| ![Successful adaptive execution](docs/sparse-adaptive-4/pulse-gain.gif) | ![Failed adaptive execution](docs/sparse-adaptive-4/pulse-loss.gif) |

*Selected replays from the independent replication compare Fixed-2 (left) with Sparse Adaptive-4 (right) under a 50 N lateral pulse. Sparse Adaptive-4 succeeded on reset 26003 (policy seed 43) and failed on reset 26007 (policy seed 42).*

## Features

- RGB-based object localization with a lightweight convolutional encoder.
- Multi-step Cartesian action prediction through imitation learning.
- Action-conditioned forward dynamics for motion forecasting.
- Residual-based execution monitoring and adaptive replanning.
- Goal-aligned action representations and iterative corrective imitation.
- Configurable continuous, fixed-interval and adaptive execution strategies.
- Reproducible simulation, paired benchmarks and trajectory visualization.

## Architecture

The system integrates perception, action generation, predictive dynamics and execution monitoring into a closed-loop control pipeline.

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

### Model components

| Component | Description | Parameters |
|---|---|---:|
| Visual encoder | RGB-based block localization | 145,602 |
| Action policy | Eight-step Cartesian action prediction | 21,272 |
| Forward dynamics model | Action-conditioned recursive prediction | 5,381 |
| **Sparse Adaptive-4 architecture** | | **172,255** |

The original three-model ensemble configuration contains 183,017 parameters. The extended-history action policy introduces five additional motion features and 640 parameters.

### Sparse adaptive execution

1. **Observe:** Estimate the block position from a fixed overhead 64 × 64 RGB image and combine it with gripper coordinates and recent motion.
2. **Plan:** Generate eight consecutive Cartesian commands in a goal-aligned coordinate frame.
3. **Predict:** Forecast block and gripper motion through the last reachable check, up to three commands ahead.
4. **Execute:** Apply commands at a simulated control frequency of 25 Hz.
5. **Monitor:** Compare observed and predicted block positions after commands one and three of the plan.
6. **Replan:** Renew the plan after four commands or interrupt earlier when the prediction residual exceeds a calibrated threshold.

Following an alarm, the controller temporarily switches to continuous replanning for eight control ticks, including the alarm tick, before resuming predictive monitoring. Sparse monitoring skips the age-two check and avoids forecasts beyond the final usable observation. Residual thresholds are calibrated on independent clean trajectories from the frozen final policies.

Ground-truth block coordinates are used for expert supervision, simulator interventions and evaluation, but are not supplied to the learned controller during inference.

![Predicted and observed trajectories](docs/dynamics-cpu/trajectories.png)

*Predicted and observed block trajectories under nominal execution, lateral displacement and actuation loss.*

See the [architecture documentation](docs/architecture.md) for model definitions, state representations and controller configurations.

## Benchmark results

Physical disturbances are introduced through a lateral force pulse of 50 N applied for 40 ms. Success requires the block to stay on the table throughout and remain within 30 mm of the target for the final five observations of a 50-command episode.

### Sparse Adaptive-4 benchmark

Sparse Adaptive-4 is the proposed failure-aware controller. Fixed-N and continuous replanning are comparison baselines that execute the same frozen short-history action policy without predictive monitoring. Fixed-N replans every N commands, while continuous replanning generates a new plan after every command.

The following results come from the independent replication on 100 held-out resets (26000–26099) across three policy training seeds, with 300 episodes per controller and condition.

| Controller | Clean success | Disturbed success | CPU inference |
|---|---:|---:|---:|
| **Sparse Adaptive-4 (proposed)** | **95.0%** | **92.0%** | **27.91 ms** |
| Fixed-2 | 96.0% | 91.7% | 30.32 ms |
| Continuous | 99.0% | 94.0% | 38.28 ms |
| Clock-based baseline | 96.7% | 91.0% | 27.93 ms |

The clock-based baseline increases replanning frequency during the known possible disturbance window without observing the disturbance. CPU inference is measured per disturbed episode; comparisons are made within the same timing run.

Sparse Adaptive-4 also achieved 92.0% disturbed success in the initial held-out evaluation (resets 25000–25099), compared with 87.7% for Fixed-2 and 87.0% for the original Adaptive-4. On that partition it used 22.92 ms of inference per disturbed episode, compared with 24.79 ms for Fixed-2 and 26.59 ms for the original Adaptive-4.

The computational saving over Fixed-2 replicated across both evaluations. The initial success advantage did not: the replication difference was +0.3 percentage points (paired 95% confidence interval −3.3 to +4.0). Statistical superiority or equivalence has not been established. See the [frozen-policy compute comparison](docs/experiments.md#frozen-policy-compute-comparison) for calibration, ablations and replication methodology.

### Original benchmark

The original benchmark evaluates 100 separate held-out simulator starts across three policy training seeds and nine controller configurations, comprising 5,400 learned-policy episodes. It establishes the policy training and dense-monitoring reference results.

#### Policy training

The framework implements three imitation learning configurations:

- **Initial corrective imitation:** Behavioural cloning fine-tuned using expert corrections collected from failed manipulation attempts.
- **Expert-only imitation:** A goal-aligned action policy trained on expert demonstrations, including responses to physical disturbances.
- **Iterative corrective imitation:** A goal-aligned policy trained through three rounds of expert supervision on learner-visited states while retaining clean demonstrations.

An extended-history variant incorporates additional temporal motion features.

#### Controller performance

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

The first four configurations use continuous replanning. Fixed and adaptive controllers share the same short-history iterative imitation policy.

CPU inference times represent mean computational cost per disturbed episode, measured using serial replays of 36 episodes per controller and excluding rendering, physics and robot communication.

![Manipulation success and computational cost](docs/robust-cpu/benchmark.png)

The table and plot show the original benchmark. The introductory demonstrations show Sparse Adaptive-4 in the independent replication. Absolute timing values across the original and later benchmarks are not directly comparable.

### Execution monitoring

| Metric | Original Adaptive-4 |
|---|---:|
| Disturbed final success | 88.7% |
| Timely disturbance-associated alarms | 65.7% |
| Median detection delay | 40 ms |
| Clean plan interruption rate | 0.90% |
| CPU inference reduction vs. continuous | 10.8% |

Detection and successful manipulation are measured separately. A successful disturbed episode does not necessarily require an alarm or adaptive intervention.

In a diagnostic evaluation on identical Fixed-4 trajectories, the prediction residual distinguished disturbed from clean execution (AUROC 0.979), but was a weak predictor of eventual failure among disturbed trials (AUROC 0.550). Predictive monitoring therefore measures execution inconsistency rather than reliably forecasting task failure.

### Perception and prediction

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| 95th percentile localization error | 3.11 mm |
| Localization within 10 mm | 99.51% |
| Reference CPU ensemble forecast latency | 1.00 ms |

Forward dynamics accuracy is evaluated against physical block trajectories recorded in MuJoCo.

| Evaluation trajectories | CPU-trained ensemble | GPU-trained ensemble |
|---|---:|---:|
| CPU-generated | 4.315 mm | 4.363 mm |
| GPU-generated | 3.800 mm | 3.854 mm |

Both ensembles are evaluated on identical inputs within each comparison using CPU inference. Errors represent mean planar prediction distance across an eight-step horizon.

The learned forward models substantially outperform stationary position prediction under nominal execution.

Detailed evaluation protocols, matched comparisons, confidence intervals and ablation studies are available in the [experiment guide](docs/experiments.md).

## Getting started

### Requirements

- Python 3.12
- PyTorch
- MuJoCo
- Gymnasium-Robotics
- Linux with Mesa EGL
- CUDA-compatible NVIDIA GPU for the full training workflow

### Installation

```bash
git clone https://github.com/imarfat/failure-aware-wam.git
cd failure-aware-wam

python3.12 -m venv .venv
source .venv/bin/activate
```

For CPU execution and testing:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
```

For GPU training, install a compatible CUDA-enabled PyTorch distribution instead.

Configure headless rendering:

```bash
export MUJOCO_GL=egl
export LIBGL_ALWAYS_SOFTWARE=1
```

### Testing

```bash
python -m pytest -q
```

The test suite covers simulation, coordinate transformations, recursive dynamics, action scheduling, experimental scoring, checkpoint provenance and trajectory validation.

CPU tests do not require pretrained checkpoints.

## Training and evaluation

### Model training

Generate demonstrations and train the visual encoder, imitation policies and forward dynamics models.

```bash
bash scripts/encoder.sh all
bash scripts/policy.sh all
bash scripts/dynamics.sh all
```

### Adaptive control

Evaluate the reference adaptive controller against fixed-interval and continuous execution strategies.

```bash
bash scripts/adaptive.sh all cpu full
```

### Robust policy benchmark

The original benchmark includes corrective demonstration collection, iterative imitation, extended-history policies and matched controller evaluation. The subsequent [frozen-policy compute comparison](docs/experiments.md#frozen-policy-compute-comparison) evaluates sparse monitoring and recalibrated residual thresholds using the same trained networks.

See the [reproduction workflow](docs/experiments.md#reproducing-the-optimization-experiments) for the required checkpoints, configurations and execution commands.

Experimental summaries, plots and selected replays are included in the repository. Raw datasets, complete trajectories and trained model weights are stored outside version control and are not currently distributed.

## Limitations

- Evaluation is restricted to simulated planar pushing with a fixed overhead camera, exact gripper coordinates and a supplied target position.
- Visual occlusion and shared perception errors can affect both state estimation and forward prediction.
- The policy and forward model are trained separately rather than through a joint world-action objective.
- The independent benefits of iterative corrective imitation and extended observation history remain statistically uncertain.
- Adaptive replanning has not demonstrated superiority over fixed-interval execution at comparable computational cost.
- Generalization to unfamiliar environments, manipulation tasks and physical robotic hardware remains untested.

## Contributing

Contributions to the framework, experimental methodology, testing and documentation are welcome.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and experimental reporting standards.

## License

This project is released under the [MIT License](LICENSE).
