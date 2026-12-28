# Failure-Aware WAM for Robotic Manipulation

**Predictive robotic control with autonomous failure detection and adaptive replanning.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-4285F4)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml/badge.svg)](https://github.com/imarfat/failure-aware-wam/actions/workflows/test.yml)

[Architecture](docs/architecture.pdf) · [Technical Report](docs/failure-aware-wam.tex) · [Experiments & Reproduction](docs/experiments.md)

A lightweight robotic manipulation system that learns to execute actions, predict their physical consequences and recover from unexpected disturbances.

The system autonomously controls a simulated Fetch robotic arm in MuJoCo using RGB observations, gripper coordinates and a target position. An action-conditioned world model predicts future motion, allowing the controller to detect execution failures and replace inconsistent action sequences.

The adaptive controller achieves **97.3% clean manipulation success and 88.7% success under physical disturbances**, while continuous execution with extended observation history achieves **96.7% disturbed success**.

| Successful adaptive recovery | Failed adaptive recovery |
| :---: | :---: |
| ![Successful recovery](docs/robust-cpu/pulse-gain.gif) | ![Failed recovery](docs/robust-cpu/pulse-loss.gif) |

*Comparative executions of fixed-interval and adaptive replanning under lateral force disturbances.*

## How it works

The system integrates perception, action generation, world modelling and adaptive control into a closed-loop execution pipeline.

1. **Observe:** Estimate the block position from a 64 × 64 RGB observation.
2. **Plan:** Generate eight consecutive Cartesian control commands.
3. **Predict:** Forecast the physical consequences of the planned actions.
4. **Execute:** Send commands to the robot at 25 Hz.
5. **Monitor:** Compare observed motion against predicted trajectories.
6. **Recover:** Interrupt inconsistent action sequences, generate corrective movements and increase replanning frequency when necessary.

```mermaid
flowchart LR
    A[Observation] --> B[Visual Encoder]
    B --> C[Action Policy]
    C --> D[World Model]
    C --> E[Robot Execution]
    E --> A
    B --> F[Failure Detection]
    D --> F
    F -->|Replan| C
    F -->|Continue| E
```

The framework supports fixed-interval action chunking, continuous replanning and prediction-driven adaptive control. Ground-truth block coordinates are reserved for training supervision and experimental evaluation.

## Architecture

| Component | Description | Parameters |
|---|---|---:|
| Visual encoder | RGB-based block localization | 145,602 |
| Action policy | Eight-step Cartesian action prediction | 21,272 |
| Forward dynamics ensemble | Three action-conditioned predictors | 16,143 |
| **Reference architecture** | | **183,017** |

The policy and forward dynamics models are trained separately using a shared state representation. Each predicted action sequence spans a horizon of 320 ms.

A single-model configuration reduces the parameter count to 172,255. An extended-history policy introduces five additional motion features and 640 parameters.

![Predicted and observed trajectories](docs/dynamics-cpu/trajectories.png)

*Predicted and observed block trajectories under nominal execution, lateral displacement and actuation loss.*

## Benchmark results

Evaluation across 100 held-out simulator starts and three training seeds, using a lateral force pulse of 50 N for 40 ms. 

Success requires the block to remain within 30 mm of the target for the final five observations of a 50-command episode.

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

The fixed-interval and adaptive controllers share the same trained iterative imitation policy, isolating the effect of the replanning strategy.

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

The first four configurations use continuous replanning. Inference times are measured per disturbed episode, excluding rendering and physics.

![Manipulation success and computational cost](docs/robust-cpu/benchmark.png)

### Perception and prediction

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| Localization within 10 mm | 99.51% |
| Mean prediction error over steps 1–8 (clean, GPU-trained ensemble) | 3.85 mm |
| Error reduction over stationary baseline | 67.9% |
| CPU ensemble forecast latency | 1.00 ms |

Goal-aligned action prediction and improved imitation training increased disturbance recovery substantially. Adaptive replanning reduced inference cost by 10.8% relative to continuous execution, although fixed two-command replanning achieved slightly higher recovery success at lower computational cost.

Full experimental methodology, ablations and confidence intervals are available in the [experiment guide](docs/experiments.md).

## Getting started

Requires Python 3.12, PyTorch, MuJoCo and Gymnasium-Robotics.

```bash
git clone https://github.com/imarfat/failure-aware-wam.git
cd failure-aware-wam

python3.12 -m venv .venv
source .venv/bin/activate
```

Install a compatible CUDA-enabled PyTorch distribution, followed by the project dependencies.

```bash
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

The [reproduction guide](docs/experiments.md#iterative-imitation) covers corrective demonstration collection, iterative policy training, temporal representations and matched evaluation of the final controllers.

## Limitations

- Evaluation is restricted to simulated planar pushing.
- Visual occlusion can degrade state estimation.
- Forward models can inherit shared perception errors.
- The independent benefit of iterative corrective imitation over expert-only training remains statistically uncertain.
- Adaptive replanning has not demonstrated superiority over fixed-interval execution at comparable computational cost.

## License

This project is released under the [MIT License](LICENSE).
