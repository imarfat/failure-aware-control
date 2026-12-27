# FetchPush experiments and reproduction guide

The experiments measure expert execution, visual localization, closed-loop policy performance and offline action-conditioned prediction. The policy and forward-model benchmarks use different reset seeds and intervention schedules. Their sample counts refer to separate comparisons.

**Reproduction** · [Environment](#runtime-environment) · [Demonstrations](#demonstration-generation) · [Encoder](#visual-encoder-training) · [Policies](#policy-training-and-evaluation) · [Forward dynamics](#forward-dynamics)

**Results** · [Scripted expert](#scripted-expert-results) · [Encoder](#encoder-results) · [GPU policies](#gpu-policy-benchmark) · [CPU policies](#cpu-policy-reference) · [Forecasts](#physical-prediction-errors)

## GPU policy benchmark

The eight-command policy achieved its highest clean success when it replanned every four commands. Replanning every two commands gave the highest observed final success after a lateral shift. The paired confidence interval for the shift success difference includes zero.

The benchmark used 6,000 rollouts across training seeds 42–44 and 100 starts. Within a training seed all chunk intervals use identical weights. BC predicts one action. Each interval below is the number of commands executed before replanning.

| Controller | Clean | Shift | Command loss | Mask | Mean / p95 inference per tick | Clean inference per episode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step BC | 32.0% | 11.4% | 30.3% | 29.3% | 1.326 / 1.654 ms | 65.67 ms |
| 8 commands | 71.7% | 9.8% | 56.7% | 64.7% | 0.334 / 1.431 ms | 16.48 ms |
| 4 commands | 82.7% | 16.3% | 70.7% | 64.0% | 0.601 / 1.533 ms | 29.76 ms |
| 2 commands | 80.3% | 20.3% | 72.7% | 70.3% | 1.092 / 1.590 ms | 53.62 ms |
| Continuous | 51.7% | 17.9% | 50.0% | 52.7% | 1.324 / 1.652 ms | 65.43 ms |

**Denominators and limitations.** Each unshifted condition has 300 trials per controller. A lateral edit caused interpenetration in at least one of the 15 controller and training-seed combinations for 59 starts. The shift comparison therefore covers 41 shared starts, or 123 trials per controller. The two-command interval led the four-command interval by 4.1 percentage points on these starts. A paired 95% bootstrap interval from −4.9 to +13.8 points includes zero. The bootstrap procedure averages across training seeds within each start and resamples starts 2,000 times with seed 42. The comparison is exploratory. The shift results may depend on the exclusion rule.

**Recovery and final success.** Recovery requires five consecutive in-goal observations at any point after the shift. Final success requires the last five observations to qualify. Continuous replanning recovered 27 times but held the goal at the end only 22 times. Full chunks encoded masked images in 165 of 300 masked episodes. Every other controller encoded at least one in all 300.

**Compute.** The 65.74 ms allowance applies to total inference time per episode. Intervals 8, 4 and 2 met it in all conditions. BC and continuous replanning slightly exceeded it under disturbance. No matched control tick missed the 40 ms deadline. The 95th percentile of complete loop time ranged from 5.88 to 6.48 ms.

**Checkpoint selection.** Across the three training seeds, BC selected epochs 1, 25 and 4. Chunking selected epochs 30, 16 and 13. BC seed 42 succeeded on 6 of 12 clean validation starts at epoch 1. No later epoch matched that count before early stopping at epoch 6, although validation action error kept falling. On the clean test starts this checkpoint succeeded 24 times out of 100. The small validation set makes selection sensitive to a few episodes.

[Training curves](policy-gpu/curves.png) · [Benchmark plot](policy-gpu/benchmark.png) · [Per-seed training](policy-gpu/training.json) · [Full metrics](policy-gpu/results.json) · [Recovery and timing](policy-gpu/diagnostics.json)

The paired replays use identical initial conditions, weights and a 40 mm shift at observation 22. Reset 5015 is the first matched start for training seed 42 where the two-command interval succeeded and the eight-command interval failed. The execution schedules can produce different trajectories before the shift.

| Two commands per plan · success | Eight commands per plan · failure |
| --- | --- |
| ![Seed 5015, two commands](policy-gpu/shift-5015-2.gif) | ![Seed 5015, eight commands](policy-gpu/shift-5015-8.gif) |

## CPU policy reference

The frozen epoch-21 encoder supplied the block position in closed-loop simulation. One pair of policies was trained with seed 42. Each row uses the same reset and disturbance schedule across controllers. The last two columns share weights. They differ only in how many commands the controller keeps before observing and planning again.

| Condition | Single-step BC | Eight commands per plan | First command only |
| --- | ---: | ---: | ---: |
| Clean | 5/20 | 14/20 | 14/20 |
| 40 mm lateral shift | 4/14 | 0/14 | 5/14 |
| Three commands suppressed | 9/20 | 14/20 | 13/20 |
| Three images masked | 6/20 | 14/20 | 12/20 |

Six starts caused gripper penetration after a state edit in at least one rollout. The matched shift comparison excludes these starts for all methods. In 10 of 20 masked episodes the full chunk ran through the mask without encoding a masked frame. Its unchanged aggregate success does not establish robustness to occlusion.

| Controller | Plan calls | Mean inference per tick | P95 inference | P95 complete loop |
| --- | ---: | ---: | ---: | ---: |
| Single-step BC | 50 | 0.898 ms | 1.266 ms | 7.730 ms |
| Eight commands per plan | 7 | 0.255 ms | 1.059 ms | 7.189 ms |
| First command only | 50 | 0.893 ms | 1.268 ms | 7.581 ms |

At one PyTorch CPU thread, feature preparation took 7.27 s. Training including validation rollouts took 39.60 s for BC (18,563 parameters, epoch 14 of 19 selected) and 58.10 s for chunking (21,272 parameters, epoch 27 of 30 selected). The encoder adds 145,602 frozen parameters. Mean clean inference costs were 44.61, 12.70 and 43.58 ms per episode respectively. The validation allowance was 44.58 ms. Small timing differences near this limit warrant repeated measurement. Only full chunks stayed below the allowance in every condition. No measured loop exceeded 40 ms.

[Training curves](policy-cpu/curves.png) · [Benchmark](policy-cpu/benchmark.png) · [Detailed results](policy-cpu/results.json) · [Timing and recovery](policy-cpu/diagnostics.json)

| Learned controller | Clean success | Shifted failure |
| --- | --- | --- |
| Single-step BC | [Seed 5002](policy-cpu/BC-success.gif) | [Seed 5000](policy-cpu/BC-failure.gif) |
| Eight-step chunk | [Seed 5001](policy-cpu/Chunk-8-success.gif) | [Seed 5000](policy-cpu/Chunk-8-failure.gif) |

The CPU estimates come from one training seed and six validation starts for checkpoint selection.

## Encoder results

The epoch-21 checkpoint localized the block within 10 mm on 5,075 of 5,100 clean frames and all 254 clean contact frames. The camera mask increased mean error by 37.84 mm on 300 matched frames. In 154 pairs, the estimated position changed by at least 40 mm with no change in ground truth. A discrepancy this large can come from visibility alone.

| Held-out frames | Median error | 95th percentile | Within 30 mm |
| --- | ---: | ---: | ---: |
| Clean | 1.15 mm | 3.11 mm | 99.96% |
| Clean during contact | 1.04 mm | 2.45 mm | 100% |
| Matched clean | 1.06 mm | 2.91 mm | 100% |
| Masked | 40.59 mm | 63.32 mm | 29.67% |

Training seed 42 used 33,405 frames from 655 valid episodes after excluding 45 invalid corrective shifts. Validation and test each used 100 separate starts. Training stopped at epoch 26 after 83.96 s on the RTX 3060 Laptop GPU. PyTorch peaked at 78.23 MiB allocated and 92 MiB reserved.

[Training curves](encoder-42/curves.png) · [Prediction overlays](encoder-42/comparisons.png) · [Error distributions](encoder-42/localization.png) · [Test metrics](encoder-42/evaluation.json) · [Training summary](encoder-42/training.json)

## Scripted expert results

50 matched reset seeds (0–49), 50 commands at 25 Hz per episode. Success requires staying on the table and holding the block centre within 30 mm of the goal for the last five observations. All 200 episodes were valid.

| Intervention | Expert successes | Median final distance |
| --- | ---: | ---: |
| Clean | 50/50 | 10.45 mm |
| 40 mm lateral shift | 49/50 | 10.42 mm |
| Three commands suppressed | 50/50 | 11.30 mm |
| Three frames masked | 50/50 | 10.45 mm |

In the shifted trial for seed 11, the last frame reached 25.68 mm. The previous four remained outside tolerance. For six command-loss trials the intended commands were already zero. Occlusion left all expert trajectories unchanged because the expert reads the true block coordinates. These checks do not measure learned recovery. See [audited results](pilot.json) and the [technical document](failure-aware-wam.tex).

## Runtime environment

All paths are relative to the repository root. The scripted expert experiment used Linux, Python 3.12, Gymnasium 1.4.0, Gymnasium-Robotics 1.4.3, MuJoCo 3.3.7, NumPy 1.26.4 and PyTorch 2.9.1+cpu. [pyproject.toml](../pyproject.toml) specifies direct dependency constraints. The following installation targets CPU simulation and tests with Mesa EGL.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
python -m wam.device
python -m pytest -q
```

The Ubuntu CI environment uses `libegl1`, `libegl-mesa0` and `libgl1-mesa-dri`. The rendering variables must be set before importing MuJoCo. The collection option `--physics-only` disables the renderer and omits the images required for vision training and GIF replay.

GPU training requires a separate CUDA-enabled PyTorch installation in `.venv`. The command `python -m wam.device --require-cuda` verifies a tensor dot product and reads back the result. A failed check stops the CUDA workflow. Software EGL rendering is independent of the PyTorch device.

## Demonstration generation

The collector requires a new output directory. This example generates the four conditions for 50 starts, verifies paired recordings and replays the shift for seed 0.

```bash
python -m wam.collect --out data/reproduction --start 0 --count 50 --kinds clean shift loss occlusion
python scripts/audit_pilot.py data/reproduction
python -m wam.replay data/reproduction/000000-shift.npz recovery.gif
```

A single-start check uses `--count 1`. Replay applies the logged commands and verifies block and gripper positions to 1 micrometre at every observation. Tests cover repeatability on one installation. Package versions and rendering backends can affect numerical reproducibility. Generated data, checkpoints and local environments are excluded from Git.

### Task and disturbance model

- [Configuration](../configs/fetch.toml) sets the horizon, goal tolerance, disturbance timing and initial training defaults.
- [Simulator](../src/wam/simulator.py) samples feasible starts 80–180 mm from the goal and appends the closed-gripper channel to normalized xyz commands.
- [Expert](../src/wam/expert.py) lifts, aligns 70 mm behind the block, descends and pushes. The expert can lift and realign after losing contact. An expert phase is privileged diagnostic data.
- [Events](../src/wam/disturbances.py) use a separate deterministic random stream. The event index k is drawn from 15 through 25. Shift translates the free joint perpendicular to the initial push after k commands, before image k. Velocity is preserved. Penetrations exceeding 0.01 mm with non-table geometry flag an invalid trial. Loss replaces actions k through k+2 with zero. Occlusion blacks out one fixed 12 × 12 region centred on the block at k in frames k through k+2.
- Training variants include a smaller lateral correction (15–30 mm) and three noisy exploratory commands. Only the simulator and demonstrator may use ground truth during collection. The [encoder](../src/wam/vision.py) receives only images.

### Episode format

The pilot archives lack the contact and camera metadata required for encoder evaluation. The dataset preparation script generates compatible splits. Each collection contains a JSON manifest with configuration and CLI arguments, a summary and one compressed NumPy archive per seed and condition. Archives load with `np.load(path, allow_pickle=False)`. Action t produces observation t+1. Positions are in world metres.

| Fields | Shape or meaning |
| --- | --- |
| rgb | (51, 64, 64, 3) uint8 RGB, omitted in physics-only mode |
| grip, block | (51, 3) xyz. Block is privileged supervision |
| goal, delta | (2,) target and injected translation |
| intended, applied | (50, 3) normalized float32 actions before and after intervention |
| contact | (51,) finger and block touched during the preceding control interval or at observation time |
| pixel, camera_lookat, camera_distance, fovy | Projected block centres and camera calibration for overlays |
| phase, distance | (50,) expert phase and (51,) planar error |
| seed, kind, k | Reset seed, condition and scheduled onset, including a reference index for clean runs |
| valid, success | Independent intervention-validity and final-hold flags. Invalid shifts cannot score success |

Imitation and dynamics windows stay within a single episode and split at injected state changes. All variants of a reset seed belong to the same partition. Matched comparisons exclude invalid shifts and report the exclusion counts. The archives retain images and labels independently of the latent representation.

## Visual encoder training

The launcher selects `.venv/bin/python` (Python 3.12 with CUDA-enabled PyTorch). It verifies a CUDA tensor operation before and after installing the simulator and plotting dependencies. The installation leaves PyTorch in place. Rendering uses software EGL. Training and evaluation require CUDA.

```bash
bash scripts/encoder.sh all
```

The individual stages below reproduce the same workflow. Each stage requires successful completion of the preceding one. Data collection reuses complete splits with matching settings. An interrupted collection requires moving the incomplete split aside before regeneration. Training requires a new output directory. Evaluation can reuse the saved checkpoint.

```bash
bash scripts/encoder.sh setup
bash scripts/encoder.sh data
bash scripts/encoder.sh train
bash scripts/encoder.sh eval
```

All data goes to `data/encoder-v1/`. The training split uses 400 clean starts (1000–1399), 200 corrective starts (2000–2199) and 100 exploratory starts (3000–3099). Invalid shifts are filtered. The validation split uses 100 clean starts (4000–4099). The test split uses 100 additional starts (5000–5099) with matched clean and masked observations. The latter are for evaluation only.

The 145,602-parameter CNN takes normalized RGB frames and regresses planar position relative to the table centre. AdamW minimizes mean squared planar distance in metres. The seed is 42, batch size 32 and epoch limit 30. After five epochs without improvement in median validation distance, training stops. Test evaluation always reloads the best validation weights.

| Location | Contents |
| --- | --- |
| runs/logs/ | Console log and environment package versions |
| runs/encoder-42/run.json | Configuration, actual seed lists, frame counts and runtime |
| runs/encoder-42/best.pt and last.pt | Best and final model weights with epoch metrics |
| runs/encoder-42/metrics.jsonl and curves.png | Epoch loss, training and validation RMSE, validation median and p95 error |
| runs/encoder-42/training.json | Best epoch, elapsed training seconds including validation and checkpoints, peak allocated and reserved CUDA memory in MiB |
| runs/encoder-42/evaluation.json and predictions.csv | Group metrics and frame-level positions and errors |
| runs/encoder-42/localization.png and comparisons.png | Error distributions and overlays at representative error percentiles |

Timing excludes dataset preparation, initialization, plotting and held-out evaluation. Memory figures measure PyTorch allocator peaks, excluding other processes and some driver overhead. Training RMSE uses each minibatch before its update. Validation uses frozen end-of-epoch weights.

Evaluation reports Euclidean distance in millimetres and fractions within 10 and 30 mm. Clean totals include all 5,100 frames. Contact means at least one geometric finger–block contact during the last 20 physics substeps or at the camera instant. Only the 300 masked frames contribute to occlusion error. Their baseline is the identical set of clean seed/time pairs. The fixed mask itself can hint at the location of the block. The test measures this intervention only. The encoder has no temporal input.

## Policy training and evaluation

Policy training requires the CUDA-enabled Python 3.12 environment, the [visual encoder](#visual-encoder-training) checkpoint at `runs/encoder-42/best.pt` and the `data/encoder-v1/{train,validation}` splits. The GPU profile stops if CUDA is unavailable.

```bash
bash scripts/policy.sh all
```

The individual stages run in the following order.

```bash
bash scripts/policy.sh train
bash scripts/policy.sh eval
bash scripts/policy.sh report
```

The smaller CPU reference uses `bash scripts/policy.sh all cpu-reference` with the same encoder and data. Training and evaluation require new output directories. Existing outputs must be moved aside before repeating either stage. Reports can be regenerated independently.

[Policy settings](../configs/policy.toml) define the following experiments.

| Profile | Training seeds | Clean validation starts per epoch | Test starts | Chunk execution intervals |
| --- | --- | ---: | ---: | --- |
| CPU reference | 42 | 6 | 20 | 8, 1 |
| GPU benchmark | 42, 43, 44 | 12 | 100 | 8, 4, 2, 1 |

The full benchmark performs 6,000 test rollouts with software EGL rendering and CPU physics. CUDA accelerates neural computation. The launcher leaves the power mode unchanged. Comparable laptop timings require a consistent power mode and connection to external power.

### Training and execution

Only valid successful expert demonstrations contribute labels. The policy training set contained 400 clean and 153 corrective episodes for 27,650 training observations. A command window stops at an episode boundary or at the next injected shift. The recovery starts a new window. Learned actions never use the true block position or expert phase. The encoder is frozen, its outputs are cached for training and its checkpoint fingerprint is verified before evaluation.

The 12 inputs are the goal minus the visual estimate, gripper xy minus that estimate, gripper height, five frame-to-frame displacements and the goal. This transformation preserves the full state and goal. Training statistics normalize each channel. Both policies use two 128-unit ReLU layers, tanh commands, masked mean absolute error per window and AdamW. Checkpoints maximize clean rollout success with validation loss as a tie-breaker. The chunked model uses interval eight for checkpoint selection. The same weights drive every chunk interval. Continuous execution keeps only the first command.

Evaluation uses starts beginning at 5000, identical disturbances and the five-observation hold rule. An invalid shift for any method or training seed excludes that start from the entire shift comparison. Reported paired intervals resample reset seeds after averaging the differences across training seeds. Costs include preprocessing, encoding, transfers and policy execution. Per-tick timings include queue-only ticks. The 40 ms deadline and the mean continuous inference budget measured on clean validation starts are reported separately from success. Power settings and rendering backends may affect timing.

### Outputs

The GPU launcher writes to `runs/policy-gpu/` and the CPU reference to `runs/policy-cpu/`. Both append console output under `runs/logs/`.

| Path within the run | Contents |
| --- | --- |
| `run.json` | Encoder fingerprint, partitions, settings, hardware and feature caching time |
| `s*-h*/` | Selected checkpoint with input statistics, epoch history and training time, including peak allocator usage on CUDA |
| `evaluation/results.json` | Aggregate and per-seed results, paired intervals, validation cost ceiling and excluded starts |
| `evaluation/episodes.csv` | Episode outcomes, contact status at scheduled intervention, timings and trace filenames |
| `evaluation/*.npz` | Recorded commands, states and RGB frames. Timing columns are inference, rendering, physics and end-to-end loop in ms |
| `curves.png`, `benchmark.png` | Learning curves and success versus inference cost |
| `diagnostics.json` | Matched timing percentiles, masked frame exposure and shift recovery times |
| `examples.json`, `*.gif` | First matched example of each available outcome per primary policy, preferring clean successes and shifted failures |

The replay verifies the recorded gripper and block positions against re-simulated commands. The green disk appears only in the presentation view. The mask covers three camera frames.

## Forward dynamics

The [dynamics configuration](../configs/dynamics.toml) specifies the encoder training and validation splits, the epoch-21 encoder and the seed-42 eight-command policy. The CPU and GPU profiles use the same frozen GPU-trained checkpoints to isolate the effect of the compute device.

The command `bash scripts/dynamics.sh all` runs the following four stages in order.

```bash
bash scripts/dynamics.sh train
bash scripts/dynamics.sh trials
bash scripts/dynamics.sh eval
bash scripts/dynamics.sh report
```

The default profile requires CUDA. To reproduce the single-thread CPU measurements, run `bash scripts/dynamics.sh all cpu-reference`. Both profiles use the full experiment. Training requires a fresh run directory. The other stages rebuild their respective outputs in place.

### Ensemble training

Each member samples 655 valid episodes with replacement. This keeps frames from the same push together. The original episodes supply 32,595 possible starting points. Training includes failed pushes and exploratory actions. A window ends before any artificial displacement, and the next observation starts a new sequence with zero initial velocity estimate.

Each model predicts a change in the two visual coordinates and three gripper coordinates. The next step uses the predicted position and displacement. The loss averages squared errors in standardized coordinates over the available steps, then over windows. All normalization statistics come from the member's training sample. The checkpoint criterion is mean planar error against the frozen encoder over all eight steps of 4,300 complete validation windows.

### Physical prediction errors

The policy executes six consecutive plans per reset for seeds 6000–6099. Each forecast starts from the camera estimate and gripper state. The stationary baseline keeps that same initial estimate for eight steps. Both are scored against MuJoCo coordinates. The main comparison averages Euclidean distances across all 4,800 clean predictions. The confidence interval uses 2,000 bootstrap resamples of entire reset seeds with random seed 42.

For the plan issued at step 16, paired trials replay the same command prefix and intended sequence from reset. A 40 mm lateral shift changes observation 18, or the actuator suppresses commands 18 through 20. Both events are hidden from the predictor. The shift comparison excludes 14 invalid placements and their paired controls. The other conditions retain all starts. The diagnostic named `known_actions_mm` reruns the model with the commands actually applied.

| CPU reference | Plans | Mean error | Stationary mean | Step 8 error | Stationary step 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 600 | 4.31 mm | 12.55 mm | 6.13 mm | 20.97 mm |
| With contact | 109 | 5.30 mm | 23.02 mm | 9.02 mm | 45.16 mm |
| Without contact | 491 | 4.10 mm | 10.23 mm | 5.49 mm | 15.60 mm |
| Lateral shift | 86 | 43.18 mm | 48.37 mm | 61.30 mm | 62.24 mm |
| Clean controls for shift | 86 | 4.60 mm | 45.13 mm | 7.71 mm | 73.56 mm |
| Command loss | 100 | 19.44 mm | 27.01 mm | 33.16 mm | 43.05 mm |
| Clean controls for loss | 100 | 4.73 mm | 44.18 mm | 7.98 mm | 72.15 mm |

A contact plan includes at least one finger–block contact. Restricting the comparison to the 238 individual clean intervals with contact gives 6.22 mm for the ensemble and 17.97 mm for the stationary estimate. The three individual models averaged 4.63, 4.44 and 4.39 mm over all clean predictions.

The CPU run took 8.78 s to cache features and 69.82 s to fit all three models. Each forecast uses 125,952 dense multiply–accumulate operations for the ensemble. With batch size one, 30 warm-ups and 300 timed runs, one model took 0.326 ms on average (p95 0.400 ms). All three together, including the mean and spread, took 1.000 ms (p95 1.114 ms). Inputs and outputs stayed on the compute device. These timings exclude the camera, encoder, policy and simulator.

[Training summaries](dynamics-cpu/training.json) · [Forecast metrics](dynamics-cpu/results.json) · [Accuracy](dynamics-cpu/accuracy.png) · [Trajectories](dynamics-cpu/trajectories.png) · [Disagreement](dynamics-cpu/disagreement.png)

### Run files

The launcher writes to `runs/dynamics-gpu/` or `runs/dynamics-cpu/` and appends the console log under `runs/logs/`.

| File | Contents |
| --- | --- |
| `run.json` | Simulation and optimizer settings, device, checkpoint hashes, seeds and caching time |
| `model-*/` | Selected `best.pt`, episode sample, training summary and per-epoch `metrics.jsonl` |
| `training.json` | All three fits, selected epochs, validation errors and CUDA allocator peaks on GPU |
| `trials.npz`, `invalid_shifts.json` | Simulator traces, paired actions and rejected starts |
| `forecasts.npz`, `forecasts.csv` | Member trajectories, ensemble estimates and per-step scores |
| `results.json` | Physical, visual and gripper errors, spread, rank correlations, intervals and latency |
| `accuracy.png`, `trajectories.png`, `disagreement.png` | Validation curves, prediction errors, paired paths and uncertainty analysis |
