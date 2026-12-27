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

The reference adaptive controller compares each camera estimate with the forecast for that step. A large prediction error, high ensemble disagreement or a stalled push can interrupt the sequence. A replacement starts from the latest observation.

The single-model variant uses 172,255 distinct network parameters. Dense monitoring encodes every frame. Sparse monitoring skips selected encoder calls between plan renewals.

## Experimental results

| Metric | Result |
|---|---:|
| Median visual localization error | 1.15 mm |
| Clean success (original GPU policy benchmark, four-step replanning) | 82.7% |
| GPU-trained dynamics prediction error | 3.85 mm |
| Prediction error reduction over stationary baseline | 67.9% |
| CPU ensemble inference latency | 1.00 ms |

### Robust pushing under lateral force

The policy predicts commands relative to the direction from the block to the goal. Three rounds of corrective imitation combined learner rollouts with 400 clean demonstrations. The standard policy still has 21,272 parameters. A separate version adds five motion features and 640 weights.

On 100 fresh starts across three training seeds, continuous replanning achieved **99.3% clean success and 94.0% success after a 50 N, 40 ms pulse**. Training on expert rollouts alone reached 93.3% after a pulse. The results leave the contribution of learner-state corrections uncertain.

![Final holds and CPU inference time for nine controllers](docs/robust-cpu/benchmark.png)

Adaptive execution with a four-command cap saved 10.8% of continuous inference time on disturbed trials. Replanning every two commands was faster and achieved 270 final holds against 266 for adaptive execution. The longer-history policy achieved the most disturbed holds (290/300) with continuous replanning.

[Matched results](docs/experiments.md#robust-policy-results) · [Failure analysis](docs/experiments.md#iterative-imitation) · [Adaptive success](docs/robust-cpu/pulse-gain.gif) · [Adaptive failure](docs/robust-cpu/pulse-loss.gif)

### Learning from failed pushes

A geometric expert took over at the first plan renewal after a lateral force pulse in failed policy rollouts. It recovered 329 of 366 training failures. Fine-tuning used the resulting 9,127 corrective labels alongside the original demonstrations.

With dense monitoring and one forward model, final success after a pulse rose from **20.3% to 27.7%**. An equal number of updates on the original data alone reached 21.3%. Clean success fell from 64.3% to 59.3%. Continuous replanning with the recovery policy achieved the highest post-pulse success (35.0%) at a similar inference cost.

The simulator applied 50 N for 40 ms and resolved contact throughout. All 4,200 trials were retained. The earlier displacement benchmarks below moved the block directly and used a different set of resets.

[Matched results](docs/experiments.md#force-pulse-results) · [Training curves](docs/recovery-cpu/curves.png) · [Successful correction](docs/recovery-cpu/pulse-gain.gif) · [Regression](docs/recovery-cpu/pulse-loss.gif)

### Sparse residual monitoring

The controller forecasts eight steps with one model and checks the predicted block position against camera estimates after commands 2, 4 and 6. On 129 matched shifts, the controller achieved 8 final holds against 26 for continuous replanning. Serial replay measured 27.8% less CPU inference time per shifted episode. Four-command replanning was faster and achieved 17 final holds.

![Clean success, displacement recovery and CPU inference cost](docs/efficient-cpu/benchmark.png)

With dense checks, replacing the ensemble with one model preserved the observed total of 13 shifted final holds. Keeping the ensemble and reducing check frequency lowered that count to 7. These comparisons use a fresh set of starts, separate from the original adaptive benchmark.

[Experiment and paired intervals](docs/experiments.md#efficiency-comparison) · [Successful recovery](docs/efficient-cpu/shift-success.gif) · [Failed recovery](docs/efficient-cpu/shift-failure.gif)

### Reference adaptive controller

The original CPU benchmark used frozen policies from three training seeds. After a 40 mm shift, adaptive replanning achieved a final hold in **23 of 123 matched trials**. Replanning every two commands achieved 24 and executing all eight achieved 9. The adaptive controller detected 78 shifts within four observations.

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

The experiments cover simulated planar pushing. The stall rule contributed to 263 of 273 clean interruptions. Removing it reduced the clean interruption rate from 12.15% to 0.43% of plans. The earlier translation benchmarks exclude physically invalid shifts. In the force benchmark, the same impulse can produce different travel distances depending on contact.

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

The sparse monitoring experiment uses the same checkpoints. The pilot has separate calibration and validation resets. The full comparison uses fresh resets for [validation and testing](docs/experiments.md#sparse-residual-monitoring).

```bash
bash scripts/efficient.sh pilot
bash scripts/efficient.sh validate
bash scripts/efficient.sh trials
bash scripts/efficient.sh report
```


The [recovery training guide](docs/experiments.md#recovery-aware-policy-training) covers corrective demonstration collection, matched fine-tuning, pilot validation and the force benchmark. The [iterative imitation experiments](docs/experiments.md#iterative-imitation) use those checkpoints and archived traces for diagnosis, retraining and comparison on fresh resets.
