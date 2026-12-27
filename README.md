# Failure-Aware World-Action Model for Robotic Manipulation

A simulated Fetch arm pushes a block toward a goal in MuJoCo at 25 Hz. An eight-command policy plans 320 ms of motion at a time. Three PyTorch models use the same initial state and command sequence to predict the block and gripper trajectories.

The control benchmark compares single-step behavioural cloning with fixed replanning intervals. A separate offline experiment measures how closely the predicted trajectories follow the simulator. The proposed adaptive controller would use the difference between the forecast and subsequent observations to interrupt a push. Its effect on recovery has not been measured.

[Architecture](docs/architecture.pdf) · [Mathematical formulation](docs/failure-aware-wam.tex) · [Experiments and reproduction](docs/experiments.md)

## Motion prediction

![Predicted and measured block trajectories for a clean push, a 40 mm lateral shift and three suppressed commands](docs/dynamics-cpu/trajectories.png)

Each replay starts with the same camera estimate and commands. The dashed blue line shows the forecast at the start of the plan. The red line tracks the simulated block. The lower panels show the position error after each command.

Across 100 held-out starts and 4,800 predictions, the ensemble reduced mean block position error from **12.55 mm to 4.31 mm**. The baseline holds the block at its initial visual estimate. Both methods use the physical block position as ground truth.

| Condition | Plans | Ensemble at step 8 | Stationary baseline at step 8 |
| --- | ---: | ---: | ---: |
| Clean | 600 | 6.13 mm | 20.97 mm |
| Clean, with contact | 109 | 9.02 mm | 45.16 mm |
| 40 mm lateral shift | 86 | 61.30 mm | 62.24 mm |
| Three commands suppressed | 100 | 33.16 mm | 43.05 mm |

The 86 matched clean controls for lateral displacement had a mean endpoint error of 7.71 mm. Fourteen shifts caused physical overlap and were excluded along with their controls.

Ensemble disagreement correlated with endpoint error on clean pushes (Spearman ρ = 0.542). It was identical for each disturbed plan and its control because the models received the same inputs before the disturbance. A shared localization error can also leave all three forecasts close to the camera estimate while far from the physical block.

The three forward models have 16,143 parameters in total. An eight-step ensemble forecast took 1.00 ms on average on one CPU thread, excluding perception, policy inference and simulation. The encoder and policy used frozen GPU-trained weights.

[Training curves and forecast errors](docs/dynamics-cpu/accuracy.png) · [Disagreement](docs/dynamics-cpu/disagreement.png) · [Metrics](docs/dynamics-cpu/results.json)

## Perception and control

![Scripted recovery after a lateral shift alongside the recorded 64 × 64 camera image](docs/recovery.gif)

The scripted expert uses the simulator state. The learned controllers use a block position estimated from a 64 × 64 RGB image, measured gripper coordinates and a separate goal. The overhead camera hides the arm above the fingers while retaining physical collisions. The green goal marker appears only in the replay.

The [GPU policy benchmark](docs/experiments.md#gpu-policy-benchmark) compares single-step cloning with execution intervals of one, two, four and eight commands for a shared eight-command policy. Replanning every four commands achieved a final hold in 82.7% of clean trials and 16.3% of valid shifted trials. Success requires the block to stay on the table and finish within 30 mm of the goal for five consecutive observations.

## Reproduction

The GPU experiments used Linux, Python 3.12, Mesa EGL and PyTorch 2.11.0+cu128 on an RTX 3060 Laptop GPU. The launchers use the CUDA-enabled environment at `.venv`.

### Installation, tests and prerequisite models

From the repository root with the environment active, the following commands install the project, run the tests, generate demonstrations and train the encoder and policies.

```bash
python -m pip install -e '.[test]'
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
python -m pytest -q
bash scripts/encoder.sh all
bash scripts/policy.sh all
```

### Forward dynamics

With the demonstrations and checkpoints listed in [dynamics.toml](configs/dynamics.toml) in place, the dynamics experiment runs independently.

```bash
bash scripts/dynamics.sh all
```

The default profile requires CUDA and writes to `runs/dynamics-gpu/`. The published CPU reference uses `bash scripts/dynamics.sh all cpu-reference` and writes to `runs/dynamics-cpu/`. Training requires a new output directory.

The [experiment guide](docs/experiments.md#forward-dynamics) lists commands for each stage, data splits, metrics and output files. Raw episodes and checkpoints remain local under `data/` and `runs/`.
