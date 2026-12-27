# Failure-Aware WAM for Robotic Manipulation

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

The adaptive controller compares each camera estimate with the forecast for that step. A large prediction error, high ensemble disagreement or a stalled push can interrupt the sequence. A replacement starts from the latest observation.

## Experimental results

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| Clean manipulation success (four-step replanning) | 82.7% |
| GPU-trained dynamics prediction error | 3.85 mm |
| Prediction error reduction over stationary baseline | 67.9% |
| CPU ensemble inference latency | 1.00 ms |

### Adaptive replanning

The CPU benchmark used frozen policies from three training seeds. After a 40 mm shift, adaptive replanning achieved a final hold in **23 of 123 matched trials**. Replanning every two commands achieved 24 and executing all eight achieved 9. The adaptive controller detected 78 shifts within four observations.

No adaptive threshold met the validation budget of 35.57 ms per episode. The comparison uses a diagnostic threshold chosen before testing. On matched batch-one replays, the CPU was faster than the RTX 3060 Laptop GPU in all 40 comparisons. After a shift, adaptive inference averaged **27.70 ms per episode on CPU and 100.04 ms on CUDA**. Neither device exceeded the 40 ms inference deadline on any individual tick.

| Adaptive recovery | Unsuccessful interruption |
| --- | --- |
| ![Adaptive recovery compared with fixed eight-command execution](docs/adaptive-cpu/shift-success.gif) | ![Early interruption that fails to recover the block](docs/adaptive-cpu/shift-failure.gif) |

[Matched benchmark](docs/adaptive-cpu/benchmark.png) · [Detection and ablations](docs/experiments.md#adaptive-control-results) · [Full metrics](docs/adaptive-cpu/results.json) · [CPU and GPU latency](docs/adaptive-cpu/paired-latency.png)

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

The experiments cover simulated planar pushing. The stall rule contributed to 263 of 273 clean interruptions. Removing it reduced the clean interruption rate from 12.15% to 0.43% of plans. The observed recovery rates depend on the exclusion of physically invalid shifts.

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

The full adaptive benchmark uses the GPU-trained checkpoints on the CPU. The second command replays the same observations on CPU and CUDA for a deployment timing comparison.

```bash
bash scripts/adaptive.sh all cpu full
bash scripts/adaptive.sh compare cpu full
```

Detailed configurations, training procedures and evaluation protocols are available in the [experiment guide](docs/experiments.md).
