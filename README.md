<h1 align="center">Failure-Aware Predictive Control</h1>

<p align="center">
  Predictive robotic control with execution monitoring and adaptive replanning.
</p>

<p align="center">
  <a href="https://docs.python.org/3.12/"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.9.1" src="https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://mujoco.org/"><img alt="MuJoCo 3.3.7" src="https://img.shields.io/badge/MuJoCo-3.3.7-4285F4"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-238636"></a>
  <a href="https://github.com/imarfat/failure-aware-control/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/imarfat/failure-aware-control/actions/workflows/test.yml/badge.svg?branch=main"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/failure-aware-control.pdf">Technical Report</a> ·
  <a href="docs/experiments.md">Experiments</a>
</p>

<p align="justify">
  <strong>Failure-Aware Predictive Control</strong> combines visual imitation learning and motion prediction for robotic manipulation in MuJoCo. A learned policy plans a sequence of movements, and a forward model predicts how the block will respond. When the observed motion deviates from the forecast, the controller replans more frequently to correct the push.
</p>

<p align="center">
  <img src="docs/sparse-adaptive-4/sparse-adaptive-4.gif" width="90%" alt="Sparse Adaptive-4 pushing a block towards a green target in three MuJoCo trials. The controller completes a nominal push, recovers from a lateral disturbance and finishes 51 mm from the goal in the final trial, outside the 30 mm tolerance.">
</p>

<p align="center">
  <em>Nominal execution, successful recovery and unsuccessful recovery. Orange arrows show the applied force in slow motion. Blue segments mark continuous replanning.</em>
</p>

<details>
<summary>Replay details and comparisons with Fixed-2</summary>

Success requires the block to stay on the table and finish within 30 mm of the goal for the last five observations. The nominal run uses replication reset 26082 and policy seed 43. In the unsuccessful recovery (reset 26007, seed 42), the block finished 51 mm from the goal, outside the 30 mm tolerance. The successful recovery uses reset 26073 and seed 43, selected for its visible lateral displacement. Both disturbed trials apply a 50 N pulse for 40 ms.

Separate side-by-side comparisons with Fixed-2 show [unsuccessful recovery](docs/sparse-adaptive-4/pulse-loss.gif) on reset 26007 and [successful recovery](docs/sparse-adaptive-4/pulse-gain.gif) on reset 26003 with policy seed 43.

</details>

## Quick Start

### Requirements

**Software** · Linux, Python 3.12, PyTorch and Mesa EGL<br>
**Hardware** · CPU for testing, CUDA-compatible NVIDIA GPU for the full training workflow

### Install

**1. Clone the repository**

```bash
git clone https://github.com/imarfat/failure-aware-control.git
cd failure-aware-control
```

**2. Create a virtual environment**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

For CPU testing, run the commands below. For GPU training, replace the first command with the appropriate [CUDA-enabled PyTorch installation](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cpu

python -m pip install -e '.[test]'
```

### Training and Evaluation

```bash
bash scripts/encoder.sh all
bash scripts/policy.sh all
bash scripts/dynamics.sh all
```

These commands train the initial encoder, policies and forward dynamics models. Follow the [reproduction workflow](docs/experiments.md#reproducing-the-optimization-experiments) for the final policies and the [frozen-policy compute comparison](docs/experiments.md#frozen-policy-compute-comparison) for sparse adaptive calibration and evaluation.

Experimental summaries, plots and selected replays are included. Raw datasets, complete trajectories and trained weights are not currently distributed.

## How It Works

The controller runs at **25 Hz** using a fixed overhead camera, gripper coordinates and a target position.

1. **Perception** · A visual encoder estimates the block’s position from a 64 × 64 RGB image.
2. **Planning** · The policy generates eight Cartesian commands.
3. **Prediction** · A forward model predicts the block’s motion up to three steps ahead.
4. **Monitoring** · The controller checks the difference between observed and predicted positions against a calibrated threshold.

**Sparse Adaptive-4** executes up to four commands per plan and checks prediction errors after the first and third commands. An alarm triggers eight ticks of continuous replanning, including the alarm tick.

The learned controller receives no ground-truth block coordinates during execution. See the [architecture guide](docs/architecture.md) for model definitions and training objectives.

<p align="center">
  <img src="docs/dynamics-cpu/trajectories.png" width="90%" alt="Predicted and observed block trajectories under three conditions.">
</p>

<p align="center">
  <em>Reference ensemble forecasts under nominal execution, lateral displacement and actuation loss.</em>
</p>

## Benchmarks

The independent replication used 100 held-out starting configurations and three policy training seeds, giving **300 episodes per controller and condition**. Disturbed episodes included a 50 N lateral pulse lasting 40 ms. All controllers used the same frozen policy for each seed.

| Controller | Clean success | Disturbed success | CPU inference |
|---|---:|---:|---:|
| **Sparse Adaptive-4** | 95.0% | 92.0% | 27.91 ms |
| Fixed-2 | 96.0% | 91.7% | 30.32 ms |
| Continuous | 99.0% | 94.0% | 38.28 ms |
| Clock-based baseline | 96.7% | 91.0% | 27.93 ms |

Sparse Adaptive-4 achieved **92.0% disturbed success** in each of two held-out evaluations. In the replication, it used **8% less CPU inference time** than Fixed-2 and **27% less** than continuous replanning. Times cover inference per disturbed episode and exclude rendering, physics and robot communication.

The success difference against Fixed-2 was +0.3 percentage points (paired 95% confidence interval −3.3 to +4.0). The results establish neither superiority nor equivalence in success.

> [!IMPORTANT]
> Evaluation covers simulated planar pushing with a fixed camera and exact gripper and goal inputs. Prediction errors can reveal unexpected motion, but they are weak predictors of eventual failure. Performance on physical robots remains untested.

See the [experiment guide](docs/experiments.md) for controller comparisons, statistical methods and reproduction instructions.

## Testing

<details>
<summary>Run the tests</summary>

From the activated environment, run the CPU tests with software rendering. No pretrained checkpoints are required.

```bash
export MUJOCO_GL=egl
export LIBGL_ALWAYS_SOFTWARE=1
python -m pytest -q
```

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and experimental reporting guidelines.

## License

Released under the [MIT License](LICENSE).
