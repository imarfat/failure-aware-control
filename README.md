# Failure-Aware World-Action Model for Robotic Manipulation

A robotic manipulation framework investigating adaptive action replanning under physical disturbances. The system combines visual state estimation, learned action chunking and action-conditioned forward dynamics to predict the physical consequences of planned movements in MuJoCo.

The objective is to improve disturbance recovery without the computational overhead of continuous replanning.

[Architecture](docs/architecture.pdf) · [Mathematical formulation](docs/failure-aware-wam.tex) · [Experimental methodology](docs/experiments.md)

![Robotic manipulation and scripted recovery](docs/recovery.gif)

## Architecture

The system consists of three learned components:

| Component | Function | Parameters |
|---|---|---:|
| Visual encoder | Block localization from RGB observations | 145,602 |
| Action policy | Eight-step Cartesian action prediction | 21,272 |
| Dynamics ensemble | Action-conditioned trajectory prediction | 16,143 |
| **Total** | | **183,017** |

The Fetch robotic arm operates at 25 Hz using 64 × 64 RGB observations, gripper coordinates and a specified goal. Each action sequence spans a prediction horizon of 320 ms.

The proposed adaptive controller compares predicted and observed states to determine when an active action sequence should be replaced.

## Experimental results

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| Clean manipulation success (four-step replanning) | 82.7% |
| GPU-trained dynamics prediction error | 3.85 mm |
| Prediction error reduction over stationary baseline | 67.9% |
| CPU ensemble inference latency | 1.00 ms |

### Forward dynamics

![Predicted and measured trajectories under physical disturbances](docs/dynamics-cpu/trajectories.png)

The dynamics ensemble predicts block and gripper motion over eight consecutive commands. Unexpected physical disturbances produce discrepancies between predicted and observed trajectories.

| Condition | Endpoint error | Stationary baseline |
|---|---:|---:|
| Clean | 6.13 mm | 20.97 mm |
| During contact (contact-containing plans) | 9.02 mm | 45.16 mm |
| Lateral displacement | 61.30 mm | 62.24 mm |
| Actuation loss | 33.16 mm | 43.05 mm |

These endpoint measurements use the CPU reference ensemble.

[Prediction accuracy](docs/dynamics-cpu/accuracy.png) · [Ensemble disagreement](docs/dynamics-cpu/disagreement.png) · [Benchmark metrics](docs/dynamics-cpu/results.json)

## Limitations

Visual occlusion substantially degrades localization accuracy. Ensemble disagreement provides information about forecast difficulty but cannot independently detect unexpected disturbances or shared perception errors.

The architecture is evaluated on simulated planar manipulation. Adaptive replanning and its effect on disturbance recovery remain to be experimentally validated.

## Reproduction

Experiments use Python 3.12, PyTorch, Gymnasium-Robotics and MuJoCo. GPU benchmarks were conducted on an NVIDIA RTX 3060 Laptop GPU.

With a CUDA-enabled PyTorch environment at `.venv`:

```bash
source .venv/bin/activate
python -m pip install -e '.[test]'

export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1

python -m pytest -q

bash scripts/encoder.sh all
bash scripts/policy.sh all
bash scripts/dynamics.sh all
```

The CPU forward dynamics reference can be reproduced with:

```bash
bash scripts/dynamics.sh all cpu-reference
```

Detailed configurations, training procedures and evaluation protocols are available in the [experiment guide](docs/experiments.md).
