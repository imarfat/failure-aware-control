# Experiments and Reproduction

This guide documents evaluation of the failure-aware robotic manipulation system in FetchPush-v4. It covers the final learned policies and execution strategies, the evaluation protocol, component benchmarks, controller ablations, policy optimization and the commands required to reproduce them. Prediction accuracy and closed-loop manipulation success are reported separately.

The experiments use different reset partitions, fitted policies and intervention schedules. Compare methods within the same matched benchmark rather than interpreting results from different experiments as a single progression on one test set.

The original JSON summaries retain historical values. See the [corrected timing rules](#metrics-and-comparison-rules) and [matched forecast results](#matched-forward-model-comparison).

## Contents

| Section | Contents |
| --- | --- |
| [Final benchmark](#robust-policy-results) | Robust pushing, expert reference, controller trade-offs and matched demonstrations |
| [Evaluation protocol](#evaluation-protocol) | Task, interventions, metrics, timing and episode format |
| [Component evaluation](#component-evaluation) | [Scripted expert](#scripted-expert-results), [encoder](#encoder-results), [GPU policies](#gpu-policy-benchmark), [CPU policies](#cpu-policy-reference), [forward dynamics](#physical-prediction-errors) |
| [Controller evaluation](#controller-evaluation) | [Adaptive control](#adaptive-control), [results and ablations](#adaptive-control-results), [CPU and CUDA](#paired-deployment-latency), [sparse monitoring](#sparse-residual-monitoring), [efficiency comparison](#efficiency-comparison) |
| [Policy optimization](#policy-optimization) | [Recovery training](#recovery-aware-policy-training), [force trials](#force-pulse-results), [iterative imitation](#iterative-imitation) |
| [Reproduction workflow](#reproduction-workflow) | [Environment](#runtime-environment), [demonstrations](#demonstration-generation), [encoder](#visual-encoder-training), [policies](#policy-training-and-evaluation), [dynamics](#forward-dynamics), [adaptive benchmark](#running-the-benchmark), [sparse benchmark](#reproducing-the-sparse-monitoring-experiment), [recovery benchmark](#reproducing-the-recovery-experiment), [robust benchmark](#reproducing-the-optimization-experiments) |

See the [README](../README.md) for the system overview and the [technical report](failure-aware-wam.tex) for the mathematical formulation.

## Robust policy results

The held-out comparison uses 100 resets (22000–22099), each paired across three policy seeds and nine controllers. All 5,400 learned-policy trials passed the intervention and matching checks. The scripted expert achieved 100/100 clean and 99/100 disturbed holds on the same starts with privileged sensing.

Each hold count is out of 300. The disturbance is a lateral 50 N force pulse lasting 40 ms. Final success and recovery follow the [evaluation protocol](#metrics-and-comparison-rules). To reproduce this comparison, see the [robust policy workflow](#reproducing-the-optimization-experiments).

The extended-history continuous controller achieved 96.7% disturbed final success. Adaptive-4 achieved 97.3% clean and 88.7% disturbed final success; Fixed-2 achieved 98.7% and 90.0%, respectively.

| Controller | Clean final | Pulse final | Recovered | Pulse CPU ms/episode | Pulse p95 ms/tick |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous recovery policy, continuous | 164 | 120 | 150 | 21.12 | 0.492 |
| Expert rollouts only, continuous | 299 | 280 | 281 | 27.65 | 0.660 |
| DAgger, continuous | 298 | 282 | 282 | 27.13 | 0.623 |
| DAgger, longer history, continuous | 294 | 290 | 290 | 28.10 | 0.641 |
| Fixed-8 | 267 | 79 | 82 | 6.30 | 0.904 |
| Fixed-4 | 283 | 211 | 212 | 11.68 | 0.913 |
| Fixed-2 | 296 | 270 | 270 | 22.34 | 0.946 |
| Adaptive, 8-command cap | 273 | 127 | 129 | 23.17 | 0.977 |
| Adaptive, 4-command cap | 292 | 266 | 267 | 24.21 | 0.761 |

The fixed and adaptive rows share the short-history DAgger weights. Timings use one CPU thread and each controller's recorded observations on the first 12 resets across three fits. Rendering and physics are excluded. No replay tick exceeded 40 ms.

Paired differences below use 95% percentile intervals from 2,000 bootstrap samples of whole resets (seed 42). Each sample retains all three fits. These intervals describe variation across starts conditional on the trained policies.

- Continuous DAgger gained 54.0 percentage points in pulse success over the previous policy [47.0, 60.7]. Its gain over the matched expert-only training control was 0.7 points [−2.7, 4.3]. The comparison does not isolate a benefit from learner-state queries.
- Longer history gained 2.7 points on pulses [−0.3, 6.0] and lost 1.3 points on clean trials [−3.0, 0.0]. The phase errors and held-out results give limited evidence for adding history.
- The four-command adaptive rule reduced CPU time relative to continuous control by 14.0% on clean episodes and 10.8% on pulses. It lost 5.3 points in pulse success [−9.7, −1.0]. Relative to fixed 2 it cost 8.4% more, with a final success difference of −1.3 points [−6.3, 3.3] and a recovery difference of −1.0 point [−6.0, 3.7]. Its 18.3-point gain over fixed 4 [12.7, 24.3] required more than twice the inference time.

The four-command rule raised alarms in the four-observation window on 197/300 pulse trials, with a median delay of 40 ms among detections. It raised 37 alarms in 4,131 clean plans. The eight-command rule had timely alarms on 146/300 and raised 18 alarms in 2,100 clean plans. Including scheduled renewals, mean time from the first affected observation to a new plan was 25.9 ms for the four-command rule, 20.4 ms for fixed 2 and zero for continuous execution. Of the 266 Adaptive-4 holds, 181 had a timely alarm and 85 did not. Of those 85, 67 had no alarm throughout. Eleven episodes began a qualifying hold at the first affected observation. A post-event hold can reflect continued success, a scheduled renewal or an alarm response. These counts cannot establish which holds an alarm caused.

[Comparison plot](robust-cpu/benchmark.png) · [Paired results](robust-cpu/results.json) · [Episodes](robust-cpu/episodes.csv) · [Replay timings](robust-cpu/latency.json) · [Frozen inputs](robust-cpu/test-lock.json)

The videos compare fixed 2 on the left with the four-command adaptive rule on the right. They show opposite outcomes on reset 22003 with the same pulse and different policy fits. Selection favors a timely alarm among discordant pairs, then the lowest reset and fit. The gain uses fit 42, where Fixed-4 also succeeds. The loss uses fit 44. Against Fixed-2 there were 24 gains and 28 losses in 300 pulse pairs. The replays render recorded commands from a different camera. The policy sees the overhead image only.

[Adaptive success](robust-cpu/pulse-gain.gif) · [Adaptive failure](robust-cpu/pulse-loss.gif) · [Replay parameters](robust-cpu/examples.json)

![Clean and disturbed manipulation success and CPU inference cost across nine controllers](robust-cpu/benchmark.png)

**Cost criterion.** The report defines comparable costs as within 5%. Adaptive-4 costs 8.4% more than Fixed-2 on the serial pulse replay. These costs fall outside the tolerance. The highest observed pulse hold rate came from continuous extended-history execution without forecasting. Timings omit acquisition and physical command dispatch. The first 12 starts are a convenience sample.

## Evaluation protocol

### Metrics and comparison rules

| Metric | Definition |
| --- | --- |
| Final success | The block remains on the table and its planar centre is within 30 mm of the goal for the last five observations of the 50-command episode. |
| Recovery | Any qualifying five-observation hold beginning at or after the first affected observation. A subsequent loss of the hold is possible. |
| Recovery time | Time from the first affected observation to the start of the first qualifying hold, reported among recovered episodes only. |
| Physical prediction error | Euclidean distance between predicted and simulator-measured block positions, reported in millimetres. |
| Observation residual | Euclidean distance between a prediction and the corresponding visual block estimate. This is the signal available to the controller, not physical ground-truth error. |
| Inference cost | Total neural control computation per episode, including applicable preprocessing, transfers, encoding, monitoring, policy calls and forecasts. Measurement scope is specified for each benchmark. |
| Tick latency | Inference time for one command, including ticks that reuse a queued action. A command interval is 40 ms. |

Episodes begin with observation 0, and action *t* produces observation *t* + 1. The learned controllers never receive true block positions, expert phase or disturbance timing. Ground truth is reserved for supervision, scripted expert execution and scoring.

For loss of command *k*, scoring starts at observation *k* + 1 and alarms through *k* count as pre-event. Earlier summaries started recovery timing at *k* and omitted alarms at *k* from the pre-event total. In the reference experiment the Adaptive median changes from 520 to 480 ms and pre-event alarms from 10 to 13. In the efficiency experiment Adaptive changes from 560 to 520 ms and Combined from 460 to 420 ms. Final success and recovery counts are unchanged. Shift timing still starts at observation *k*.

The principal comparisons pair reset seeds and intervention schedules across controllers. Where specified, paired confidence intervals use 2,000 bootstrap resamples of complete resets after averaging differences across the fitted policy seeds. The results characterize these fitted policies, not arbitrary future training runs. Exact seed ranges, denominators, exclusion rules and timing protocols are given with each experiment.

The earlier benchmarks inject an instantaneous lateral translation. The later recovery and robust-policy experiments use a physical force pulse. These protocols should not be pooled or compared as if they were identical. Inference-only serial replay timing also differs from live validation and end-to-end simulation timing.

### Task and disturbance model

- [Configuration](../configs/fetch.toml) sets the horizon, goal tolerance, disturbance timing and initial training defaults.
- [Simulator](../src/wam/simulator.py) samples feasible starts 80–180 mm from the goal and appends the closed-gripper channel to normalized xyz commands.
- [Expert](../src/wam/expert.py) lifts, aligns 70 mm behind the block, descends and pushes. The expert can lift and realign after losing contact. An expert phase is privileged diagnostic data.
- [Events](../src/wam/disturbances.py) use a separate deterministic random stream. The event index k is drawn from 15 through 25. Shift translates the free joint perpendicular to the initial push after k commands, before image k. Velocity is preserved. Penetrations exceeding 0.01 mm with non-table geometry flag an invalid trial. Loss replaces actions k through k+2 with zero. Occlusion blacks out a fixed 12 × 12 region in frames k through k+2. The simulator centres it on the true block position at k, so the mask location can convey position information.
- Training variants include a smaller lateral correction (15–30 mm) and three noisy exploratory commands. Only the simulator and demonstrator may use ground truth during collection. The [encoder](../src/wam/vision.py) receives only images.

### Physical intervention

Replaying the 362 invalid translations from 3,300 prior displacement trials reproduced 60 overlaps with the left finger, 106 with the right and 196 with both. Only 98 followed a recorded gripper contact. Moving the block instantaneously could therefore create collisions even from a contact-free state. Excluding a reset whenever any policy or controller encountered an overlap removed 57 of 100 resets.

The force experiment applies a horizontal 50 N load at the block centre for one 40 ms command, or 20 physics substeps. The onset and sign use the same seeded sampling rule as the translation experiment. The direction is perpendicular to the initial block-to-goal vector. The simulator restores the previous external load after the step. It never writes a new block pose during these trials.

A force sweep on 24 free-slide resets compared 50, 51, 52 and 58 N. The corresponding median displacements after eight commands were 40.74, 42.25, 44.24 and 57.20 mm. The selected 50 N pulse gave a range of 27.95–53.13 mm. It matches the earlier 40 mm scale approximately in free sliding. Friction, initial motion and gripper contact affect realized displacement. Success rates from these two disturbance protocols are not directly comparable.

All trials retain the original [final success criteria](#metrics-and-comparison-rules). Invalid clocks, solver warnings or nonfinite states stop the run. The scoring pass verifies common starts and force vectors across controllers, plus identical block trajectories through observation *k* for each clean and force pair. A force on command *k* first affects observation *k* + 1. Detection and recovery clocks start at that observation. The recorded lateral motion projects the block displacement from *k* to *k* + 4 onto the force direction.

[Intervention measurements and collision audit](recovery-cpu/protocol.json)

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

### Controller terminology

| Name | Execution strategy |
| --- | --- |
| Single-step BC | Separate behavioural cloning policy that predicts one action. |
| Fixed-8, Fixed-4, Fixed-2 | Execute eight, four or two commands from an eight-command policy before renewal. |
| Continuous | Execute the first command of a freshly predicted eight-command sequence at every tick. |
| Adaptive | Replace the active sequence when the relevant detector triggers, or when the execution cap is reached. The original, efficient and robust variants differ in detector configuration and cap. |
| Dense / Single / Sparse / Combined | Specific residual-monitoring ablations defined in [Sparse residual monitoring](#sparse-residual-monitoring). Dense monitoring in the recovery experiment refers to the single-model detector used there. |

## Component evaluation

### Scripted expert results

50 matched reset seeds (0–49), 50 commands at 25 Hz per episode. Success requires staying on the table and holding the block centre within 30 mm of the goal for the last five observations. All 200 episodes were valid.

| Intervention | Expert successes | Median final distance |
| --- | ---: | ---: |
| Clean | 50/50 | 10.45 mm |
| 40 mm lateral shift | 49/50 | 10.42 mm |
| Three commands suppressed | 50/50 | 11.30 mm |
| Three frames masked | 50/50 | 10.45 mm |

In the shifted trial for seed 11, the last frame reached 25.68 mm. The previous four remained outside tolerance. For six command-loss trials the intended commands were already zero. Occlusion left all expert trajectories unchanged because the expert reads the true block coordinates. These checks do not measure learned recovery. See [audited results](pilot.json) and the [technical document](failure-aware-wam.tex).

### Encoder results

The epoch-21 checkpoint localized the block within 10 mm on 5,075 of 5,100 clean frames and all 254 clean contact frames. The camera mask increased mean error by 37.84 mm on 300 matched frames. In 154 pairs, the estimated position changed by at least 40 mm with no change in ground truth. A discrepancy this large can come from visibility alone.

| Held-out frames | Median error | 95th percentile | Within 30 mm |
| --- | ---: | ---: | ---: |
| Clean | 1.15 mm | 3.11 mm | 99.96% |
| Clean during contact | 1.04 mm | 2.45 mm | 100% |
| Matched clean | 1.06 mm | 2.91 mm | 100% |
| Masked | 40.59 mm | 63.32 mm | 29.67% |

Training seed 42 used 33,405 frames from 655 valid episodes after excluding 45 invalid corrective shifts. Validation and test each used 100 separate starts. Training stopped at epoch 26 after 83.96 s on the RTX 3060 Laptop GPU. PyTorch peaked at 78.23 MiB allocated and 92 MiB reserved.

[Training curves](encoder-42/curves.png) · [Prediction overlays](encoder-42/comparisons.png) · [Error distributions](encoder-42/localization.png) · [Test metrics](encoder-42/evaluation.json) · [Training summary](encoder-42/training.json)

### GPU policy benchmark

The eight-command policy achieved its highest clean success when it replanned every four commands. Replanning every two commands gave the highest observed final success after a lateral shift. The paired confidence interval for the shift success difference includes zero.

The benchmark used 6,000 rollouts across training seeds 42–44 and 100 starts. Within a training seed all chunk intervals use identical weights. BC predicts one action. Each interval below is the number of commands executed before replanning.

| Controller | Clean | Shift | Command loss | Mask | Mean / p95 inference per tick | Clean inference per episode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step BC | 32.0% | 11.4% | 30.3% | 29.3% | 1.326 / 1.654 ms | 65.67 ms |
| Fixed-8 | 71.7% | 9.8% | 56.7% | 64.7% | 0.334 / 1.431 ms | 16.48 ms |
| Fixed-4 | 82.7% | 16.3% | 70.7% | 64.0% | 0.601 / 1.533 ms | 29.76 ms |
| Fixed-2 | 80.3% | 20.3% | 72.7% | 70.3% | 1.092 / 1.590 ms | 53.62 ms |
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

### CPU policy reference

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

#### Matched forward model comparison

**Corrected analysis.** The historical CPU and GPU runs independently generated policy rollouts. Their clean errors of 4.31 and 3.85 mm used different targets despite identical reset seeds. Physical block paths differ by more than 1 µm in 499 of 600 clean plans. The archives retain 86 and 83 valid shifts, respectively. Their separate historical errors remain valid descriptions of their own trajectories.

Both frozen ensembles were re-evaluated in float32 on one CPU thread. Each row uses the same archived initial state, intended actions and physical targets for both fits. Errors average all eight forecast ages for 600 clean plans. The difference is GPU-trained minus CPU-trained. Paired 95% percentile intervals resample all six plans together by reset, with 2,000 draws and seed 42.

| Trajectory archive | Stationary (mm) | CPU fit (mm) | GPU fit (mm) | Difference (mm) and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| CPU-generated | 12.553 | 4.315 | 4.363 | +0.048 [0.013, 0.083] |
| GPU-generated | 12.013 | 3.800 | 3.854 | +0.053 [0.019, 0.087] |

These small differences favor the CPU fits on clean plans. The intervals condition on the trained checkpoints. Training hardware, numerical effects and fit variation cannot be separated here. The two rows reuse starts and should not be pooled. The original GPU run took 205.08 s for three fits, reported 9.24 ms per device-resident ensemble forecast and peaked at 81.26 MiB allocated. Historical standalone latency summaries lack per-call samples. The corrected accuracy analysis did not retime either run.

With the original local runs and checkpoints, use `python scripts/reanalyze.py --out runs/reanalysis` to regenerate the per-plan errors, corrected timing and alarm summaries in a new directory.

## Controller evaluation

### Adaptive control

The [control configuration](../configs/adaptive.toml) uses the frozen encoder, single-step and eight-command policies from the GPU policy benchmark and the three GPU-trained forward models. The same ensemble serves every policy seed. Only the encoder estimate, gripper coordinates and goal enter the controller. Physical positions, contact labels and event times are available to the scorer.

#### Decisions and data splits

The controller encodes one image per tick. Each new plan produces eight open-loop predictions. At age *j*, the residual is the planar distance between the current estimate and prediction *j*. Spread is the square root of the trace of the sample covariance of the three predicted block positions.

| Resets | Use |
| --- | --- |
| 6999 | Timing warm-up |
| 7000–7039 | Per-policy 95th percentiles of clean residual and spread at ages 1–7, each floored at 1 mm |
| 8000–8011 | Closed-loop validation of the threshold grid and fixed intervals in all four conditions |
| 9000–9099 | Held-out matched evaluation after recording the threshold and input hashes |

An early replacement requires at least two executed commands. Either signal can trigger if it exceeds its age-specific scale times the multiplier. A stall can trigger from age three. Four observations must place the gripper within 65 mm horizontally and 15 mm vertically of the 421 mm pushing height. The estimated goal distance must exceed 30 mm and have decreased by less than 5 mm over those three intervals. Replacement clears stall history, retains the preceding observation for displacement estimation and immediately sends the new first command. Expiry at age eight is a scheduled renewal.

The validation budget equals the mean clean inference time of continuous replanning per episode. The smallest multiplier in {1, 1.5, 2, 3, ∞} must meet that budget and the 40 ms p95 tick limit in each condition, with interruptions on fewer than 10% of clean plans. Infinity disables the two numerical thresholds but retains stalls. If no candidate qualifies, the diagnostic run uses the smallest finite multiplier below the clean interruption cap, or 1.5 if none passes the cap. This fallback does not satisfy the deployment criterion. The fixed comparator maximizes pooled disturbed validation success among intervals within budget, breaking ties by lower cost.

#### Scoring and ablations

Invalid placements exclude the reset from every shifted comparison across controllers and policy seeds. This selects a controller-dependent subset. Reference Adaptive held in 23/123 matched cases and 35/142 individually valid cases removed by matching. In the efficiency benchmark Combined held in 8/129 matched and 22/136 individually valid removed cases. The unmatched groups describe sensitivity only. Pulse experiments retain every reset. The other conditions retain it. Final success, recovery and recovery time use the [common metric definitions](#metrics-and-comparison-rules).

A detection is the first interruption at observations *k* through *k* + 3 for a shift or *k* + 1 through *k* + 4 for command loss. Delays start at the first affected observation. Zero delay means the same tick. The score measures temporal coincidence, including stalls. Clean false alarms count early replacements per issued plan. The mask metric counts episodes with an alarm during the three obscured frames. Leftover commands at termination do not count as discards.

The ablations remove the residual, disagreement or stall trigger individually and include a residual-only rule. They share the full controller's scales and threshold. All retain forecast computation. Paired 95% intervals resample complete resets 2,000 times with seed 42 after averaging policy-seed differences. The paired replays prioritize no pre-event interruption, detection within the window, different outcomes from fixed eight-command execution, then the lowest training and reset seeds. Each replay checks the block and gripper positions against the trace to 1 micrometre.

### Adaptive control results

The CPU experiment covered 12,000 episodes across policy seeds 42–44 and resets 9000–9099. All ten controllers shared the event time and direction for each reset. In 59 resets at least one shift caused penetration. Excluding those resets for all methods left 41 matched starts × 3 policies = 123 shifted trials per controller. The other conditions each retained 300 trials per controller.

**Validation.** The continuous controller set a 35.57 ms allowance per episode. All adaptive candidates met the 40 ms p95 tick limit, but each exceeded the episode allowance. The diagnostic multiplier of 3 interrupted 9 of 256 clean validation plans and required 40.80–45.17 ms per episode across conditions. Validation selected the two-command interval as the fixed comparator.

**Closed-loop outcomes.** The first four columns report final holds. Recovery counts any qualifying hold after the shift. Times are medians among recoveries. Discards are mean commands per shifted episode, excluding the terminal suffix.

| Controller | Clean /300 | Shift /123 | Loss /300 | Mask /300 | Recovered /123 | Recovery ms | Discards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step BC | 70 | 14 | 83 | 88 | 16 | 680 | 0 |
| Fixed-8 | 207 | 9 | 180 | 183 | 10 | 920 | 0 |
| Fixed-4 | 256 | 21 | 225 | 213 | 22 | 840 | 48 |
| Fixed-2 | 238 | 24 | 209 | 193 | 25 | 680 | 144 |
| Continuous | 171 | 20 | 152 | 149 | 26 | 580 | 343 |
| Adaptive | 209 | 23 | 172 | 188 | 24 | 900 | 9.93 |

The adaptive minus two-command final success difference after shifts was −0.81 percentage points (paired 95% interval −11.38 to +9.76). Compared with executing all eight commands it was +11.38 points (+4.07 to +20.33). These are diagnostic results above the validation budget. Policy seeds 42, 43 and 44 achieved 14, 5 and 4 adaptive final holds respectively, each from 41 valid shifts.

**Detection.** The adaptive controller detected 78/123 shifts and missed 45. Mean delay was 22.05 ms and median delay was zero among detections. In 300 command-loss episodes, 158 triggered within the window, with a mean delay of 79.24 ms and a median of 80 ms. The controller interrupted 273 of 2,247 clean plans across 63 of 300 episodes. Masking alone coincided with an interruption in 207 of 300 episodes.

| Trigger set | Shifts detected /123 | Shift final holds /123 | Loss detected /300 | Clean alarms / plans | Alarms during mask /300 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 78 | 23 | 158 | 273 / 2,247 | 207 |
| Without residual | 34 | 9 | 155 | 273 / 2,247 | 147 |
| Without spread | 78 | 23 | 158 | 273 / 2,247 | 204 |
| Without stall | 63 | 24 | 40 | 9 / 2,102 | 150 |
| Residual only | 63 | 24 | 40 | 9 / 2,102 | 147 |

Removing the residual trigger reduced shifted final success by 11.38 percentage points (paired 95% interval +4.07 to +19.53 for the full rule minus this ablation). Removing disagreement did not change shifted final success. The stall trigger increased timely alarms during command loss but contributed to 263 of 273 clean interruptions. A prompt alarm alone did not guarantee recovery.

**CPU-only timing run.** This measurement preceded the paired device comparison. The first 12 valid starts per condition and all three policy seeds supplied 36 episode replays per controller and condition. Each replay uses a single PyTorch CPU thread. No timed inference call exceeded 40 ms. The live validation measurements and serial replay measurements have different workloads. The smaller replay times do not change validation eligibility.

| Controller | Shift inference ms / episode | Shift p95 ms / tick | Mean policy calls per shifted test episode |
| --- | ---: | ---: | ---: |
| Single-step BC | 19.35 | 0.405 | 50 |
| Fixed-8 | 4.82 | 0.392 | 7 |
| Fixed-4 | 9.07 | 0.393 | 13 |
| Fixed-2 | 17.80 | 0.394 | 25 |
| Continuous | 19.39 | 0.409 | 50 |
| Adaptive | 26.04 | 1.483 | 7.96 |

[Benchmark](adaptive-cpu/benchmark.png) · [Run configuration](adaptive-cpu/manifest.json) · [Calibration and validation](adaptive-cpu/decision.json) · [Matched outcomes](adaptive-cpu/results.json) · [CPU timing](adaptive-cpu/latency.json)

In the [successful replay](adaptive-cpu/shift-success.gif) the adaptive controller replaced six commands at observation 18 and finished 21.88 mm from the goal. The fixed eight-command policy finished 38.65 mm away. In the [failed replay](adaptive-cpu/shift-failure.gif) the adaptive controller reacted one tick after the shift but finished 115.12 mm from the goal. Fixed execution finished 14.03 mm away. Both replays use policy seed 42. The [example metadata](adaptive-cpu/examples.json) identifies the resets and intervention times.

#### Paired deployment latency

The CPU and CUDA passes replayed the same recorded inputs with the same frozen checkpoints and threshold. Each controller ran on 12 resets × 3 policy seeds × 50 ticks per condition. The CPU pass ran first with one PyTorch thread. The CUDA pass used an NVIDIA RTX 3060 Laptop GPU with synchronization at each timing boundary. Both used PyTorch 2.11.0+cu128 and batch size one.

![Mean episode inference time on CPU and CUDA across all controllers and conditions](adaptive-cpu/paired-latency.png)

The table reports adaptive inference in milliseconds. The ratio divides the CUDA episode mean by the CPU episode mean. Each tick percentile pools 1,800 measurements.

| Condition | CPU per episode | CUDA per episode | CUDA / CPU | CPU p95 per tick | CUDA p95 per tick |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 25.870 | 91.783 | 3.55× | 1.520 | 9.384 |
| Lateral shift | 27.700 | 100.042 | 3.61× | 1.588 | 9.602 |
| Command loss | 26.872 | 101.572 | 3.78× | 1.528 | 9.526 |
| Occlusion | 26.638 | 101.227 | 3.80× | 1.529 | 9.602 |

The CPU had lower mean inference time for all 40 controller and condition pairs. Mean policy call counts matched between devices in each pair. On shifted trials, continuous replanning averaged 20.469 ms per episode on CPU and 45.650 ms on CUDA. Adaptive inference took 1.35 times as long on CPU and 2.19 times as long on CUDA.

The largest inference times across 72,000 ticks per device were 3.034 ms on CPU and 13.503 ms on CUDA. No timed call exceeded 40 ms. Rendering and physics are excluded. The paired run measures latency on recorded inputs and cannot establish closed-loop recovery rates or compliance with the validation episode budget.

The [paired measurements](adaptive-cpu/paired-latency.json) include all ten controllers, conditions, runtime settings and reset IDs. The comparison command writes the figure alongside the JSON. The published figure can also be regenerated directly from the saved summary.

```bash
PYTHONPATH=src MUJOCO_GL=egl MPLBACKEND=Agg .venv/bin/python -m wam.adaptive_report --run docs/adaptive-cpu --paired-only
```

### Sparse residual monitoring

The CPU comparison reuses the saved encoder, policies and dynamics weights. The original adaptive controller and its error-only ablation use the published [reference thresholds](adaptive-cpu/decision.json). The latter disables stall and disagreement alarms but retains the ensemble calculations. This pair isolates the effect of using only the residual to interrupt a plan.

The four additional controllers compute the block residual without estimating disagreement or testing for stalls. Each issues eight-step plans. The single model is the first ensemble member (training seed 101), fixed before calibration. Its forecasts replace the ensemble mean. No networks are trained during this experiment.

| Controller | Forecaster | Ages eligible for interruption | Comparison |
| --- | --- | --- | --- |
| Dense | Mean of three | 2–7 | Recalibrated residual reference |
| Single | One model | 2–7 | Change forecaster at the same cadence |
| Sparse | Mean of three | 2, 4, 6 | Change cadence with the same forecasts |
| Combined | One model | 2, 4, 6 | Apply both changes |

Ages count commands already sent from the current plan. The sparse controller buffers an unchecked frame and its gripper coordinates. On renewal it encodes that frame if it immediately precedes the new plan. The policy and dynamics therefore receive a one-tick displacement even after an interruption. This reduces encoder calls while maintaining the same image stream. Rendering and physics remain outside the inference timer.

#### Pilot observations

On six validation starts, the clean alarm criterion selected 1.5. After displacement, the dense ensemble finished in goal three times, the single model twice and the sparse ensemble zero times. The combined controller finished in goal twice. Continuous replanning achieved three final holds. Combined inference averaged 22.41 ms per shifted episode against 27.69 ms for continuous replanning and passed the 29.41 ms clean allowance in all conditions. This small sample served to check control behavior and timing. The main experiment estimates its thresholds independently.

[Detailed pilot results](efficient-cpu/pilot.json)

#### Serial validation

The main experiment selected 3.0. At 2.0 the dense ensemble interrupted 7 of 256 clean plans and the single model interrupted 5 of 255. At 3.0 each interrupted 4 of 255. The sparse controllers interrupted 3 of 254. Four invalid shifted placements left 24 matched validation trials per method. Each other condition retained 36.

Mean inference time per 50-command episode is in milliseconds. The last column gives the highest p95 tick time across conditions.

| Controller | Clean | Shift | Loss | Mask | Max p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 37.02 | 36.00 | 36.84 | 35.89 | 2.00 |
| Error-only | 35.87 | 34.86 | 35.06 | 35.23 | 1.92 |
| Dense | 34.76 | 34.06 | 34.64 | 34.14 | 1.82 |
| Single | 29.55 | 29.38 | 29.67 | 28.52 | 1.11 |
| Sparse | 26.55 | 26.07 | 26.41 | 25.63 | 2.27 |
| Continuous | 31.39 | 30.21 | 32.12 | 32.65 | 0.96 |
| Combined | 21.54 | 21.60 | 22.90 | 22.61 | 1.62 |

Single, sparse and combined met the 31.39 ms common allowance in every condition. Timing varied between blocks. Continuous replanning itself exceeded its clean mean during loss and occlusion. Its earlier clean mean was 29.61 ms, under which the single model narrowly missed the allowance during loss (29.67 ms). The combined controller met either allowance. Its shift success was 3/24 against continuous replanning's 4/24. Eligibility measures cost only.

[Configuration and checkpoint hashes](efficient-cpu/manifest.json) · [Independent comparisons](efficient-cpu/independent-summary.json) · [Frozen thresholds and validation](efficient-cpu/decision.json) · [Test lock](efficient-cpu/test.json)

### Efficiency comparison

The 13,200 test episodes cover 100 fresh resets, three policy seeds, four conditions and eleven controllers. A shift caused penetration for at least one controller or policy on 57 resets. This left 43 shared starts and 129 shifted trials per controller. The results describe those valid starts. The other conditions retained all 300 trials per controller.

![Matched success and CPU cost by controller](efficient-cpu/benchmark.png)

The first four columns count final holds. The remaining columns describe shifted episodes. Recovery counts any qualifying hold, with median time among recoveries only. Discards are commands per episode. The final two columns use 36 serial CPU replays per controller. Physics and rendering are excluded.

| Controller | Clean /300 | Shift /129 | Loss /300 | Mask /300 | Recovered /129 | Median ms | Discards | ms/episode | p95 ms/tick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step BC | 77 | 13 | 77 | 75 | 16 | 680 | 0.00 | 21.32 | 0.51 |
| Fixed-8 | 214 | 5 | 175 | 188 | 5 | 920 | 0.00 | 5.34 | 0.45 |
| Fixed-4 | 241 | 17 | 221 | 177 | 17 | 920 | 48.00 | 10.04 | 0.46 |
| Fixed-2 | 236 | 17 | 211 | 181 | 19 | 720 | 144.00 | 19.70 | 0.49 |
| Continuous | 158 | 26 | 150 | 141 | 27 | 720 | 343.00 | 21.30 | 0.52 |
| Adaptive | 215 | 16 | 169 | 175 | 17 | 800 | 11.94 | 29.25 | 1.70 |
| Error-only | 215 | 13 | 172 | 167 | 13 | 840 | 6.56 | 28.29 | 1.70 |
| Dense | 214 | 13 | 172 | 163 | 13 | 840 | 5.71 | 27.62 | 1.61 |
| Single | 214 | 13 | 172 | 167 | 13 | 880 | 5.15 | 21.85 | 0.85 |
| Sparse | 214 | 7 | 171 | 163 | 7 | 880 | 5.53 | 21.08 | 1.90 |
| Combined | 214 | 8 | 172 | 167 | 8 | 860 | 4.70 | 15.37 | 1.17 |

#### Detection and ablations

Delay is the mean over detections within four observations. Mask alarms count episodes with an interruption during the three obscured frames. Encoder counts include cached images processed at renewal.

| Controller | Clean alarms / plans | Shifts detected /129 | Shift delay (ms) | Loss detected /300 | Mask alarms /300 | Encodes per shift episode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 251/2235 | 86 | 23.7 | 176 | 221 | 50.00 |
| Error-only | 22/2112 | 81 | 25.2 | 51 | 168 | 50.00 |
| Dense | 17/2108 | 78 | 21.0 | 43 | 158 | 50.00 |
| Single | 16/2107 | 74 | 24.9 | 31 | 154 | 50.00 |
| Sparse | 17/2108 | 68 | 34.7 | 39 | 143 | 31.33 |
| Combined | 15/2106 | 69 | 37.1 | 27 | 135 | 31.22 |

**Residual-only interruption.** With the original scales, removing stall and spread alarms reduced the clean interruption fraction from 11.23% to 1.04%. Command-loss detections fell from 176 to 51. The shifted final hold difference was −2.33 percentage points (paired 95% interval −5.43 to 0.00).

**Single-model forecasting.** With dense monitoring, using model 101 reduced mean shifted replay inference from 27.62 to 21.85 ms. Both controllers achieved 13 final holds. The paired difference was 0.00 points (−2.33 to +2.33). Equal totals do not establish equivalence.

**Sparse monitoring.** With the three-model mean, checking only even ages lowered shifted replay cost to 21.08 ms. Shift detections fell from 78 to 68 and final holds from 13 to 7, a difference of −4.65 points (−9.30 to −1.55).

**Combined controller.** Shifted CPU inference fell 27.8% relative to continuous replanning and 47.4% relative to the original adaptive rule. The combined controller achieved 8/129 final holds against 26/129 for continuous replanning, a difference of −13.95 points (−20.93 to −6.20). Its difference from the original adaptive rule was −6.20 points (−10.85 to −2.31). Policy seeds 42, 43 and 44 achieved 6, 1 and 1 shifted holds. The intervals resample resets and condition on those three trained policies.

The combined controller met the clean alarm objective (0.71% of plans), the validation allowance and the 2 ms p95 inference objective. Shifted serial replay averaged 15.37 ms, below 18 ms, while live shifted validation averaged 21.60 ms. No serial replay tick exceeded 40 ms. Clean success (71.3%) and shifted success (6.2%) fell short of the 80% and 20% objectives. Four-command replanning had lower measured shifted inference cost and more observed final holds in both conditions. The paired interval for the combined minus four-command shift difference spans zero (−15.50 to +0.78 points).

#### Matched replays

The left panel uses continuous replanning. The right panel shows the combined controller. Both use policy seed 42. Selection prioritizes no pre-event interruption, a timely detection, opposite outcomes, then the lowest policy seed and reset. The examples illustrate behavior and do not estimate success rates.

| Shift detected on the same tick | Shift detected one tick later |
| --- | --- |
| ![Successful sparse recovery](efficient-cpu/shift-success.gif) | ![Failed sparse recovery](efficient-cpu/shift-failure.gif) |

On reset 13068 the combined controller discarded six commands at tick 18 and finished 26.57 mm from the goal. On reset 13004 it first interrupted at tick 18 after a shift at tick 17 and finished 141.40 mm away. Different action schedules can change the state before the disturbance. The examples cannot isolate a causal effect of one tick of delay.

[Matched outcomes and paired intervals](efficient-cpu/results.json) · [CPU timing](efficient-cpu/latency.json) · [Replay metadata](efficient-cpu/examples.json)

## Policy optimization

### Recovery-aware policy training

The recovery-aware training experiment uses the [physical force intervention](#physical-intervention) and collects expert corrections from failed learned-policy executions.

#### Corrective demonstrations

| Partition | Reset seeds | Use |
| --- | --- | --- |
| Free slide | 14000–14023 | Select a force magnitude with the gripper raised |
| Collection | 15000–15479 | Generate training corrections |
| Held-out corrections | 16000–16059 | Score checkpoint candidates |
| Pilot | 17000–17011 | Check closed-loop performance before testing |
| Test | 18000–18099 | Final paired comparison |

Each collection reset uses one frozen policy in rotation across seeds 42–44. The controller monitors every frame with forward model 101, using the original dense single-model residual scales and multiplier 3. After a failed episode, the simulator replays its commands and pulse up to the first actual interruption or scheduled renewal following the force. Replay checks the block, gripper and goal positions within 10 nm and the force components within 10⁻⁸ N. The camera frame must match exactly. The geometric expert takes over at that state with the remaining episode time.

Only successful expert suffixes supply action labels. The preceding image and gripper position supply one-tick velocity context. Failed actions remain in the local traces for replay. The controller never receives simulator block coordinates or disturbance timing.

| Split | Source pushes | Failed pushes | Expert recoveries | Action labels |
| --- | ---: | ---: | ---: | ---: |
| Training | 480 | 366 | 329 | 9,127 |
| Holdout | 60 | 49 | 40 | 1,078 |

Successful corrections represent the subset recoverable by this expert within the remaining time. The 37 unsuccessful training corrections supply no targets. The three policy copies share the pooled correction set.

#### Fine-tuning and pilot

Each 21,272-parameter policy starts from its own frozen eight-command checkpoint. The network, normalization buffers, encoder and forward model remain unchanged in structure. AdamW uses a learning rate of 0.0001 and weight decay of 0.0001 for 12 epochs. Each batch contains 83 examples from the original 27,650 labels and 45 sampled corrective examples. The continuation control replaces those 45 examples with draws from the original data. Both fits use 334 updates per epoch, the same optimizer settings and the same checkpoint criterion.

Selection minimizes 0.65 times the original validation loss plus 0.35 times the corrective holdout loss. Each term is the masked mean absolute error on normalized action coordinates. Both variants selected epoch 12 for all three seeds. The three recovery fits took 11.19 seconds on one CPU thread after feature extraction. Mean held-out corrective error was 0.0840 for the parent, 0.0808 for continued training and 0.0729 for the recovery mixture. Original validation errors were 0.0436, 0.0400 and 0.0406 respectively.

![Mean held-out errors with minimum and maximum across three seeds](recovery-cpu/curves.png)

In the dense pilot, the parent, continuation and recovery policies achieved 3, 6 and 9 final holds after the pulse, respectively, out of 36. Clean counts were 20, 21 and 18. The continuation control isolates the effect of replacing original training examples with corrections under the same optimization budget. It uses corrective holdout loss in selection but receives no corrective gradients.

[Collection](recovery-cpu/collection.json) · [Frozen inputs](recovery-cpu/manifest.json) · [Recovery training](recovery-cpu/training.json) · [Continuation training](recovery-cpu/continued.json) · [Pilot](recovery-cpu/pilot.json)

#### Force pulse results

All 4,200 trials passed the simulator and matching checks. The comparison covers 100 unseen resets × three policy seeds × two conditions × seven controller and policy combinations. Dense monitoring encodes every frame and compares the camera estimate with the forecast from model 101 at ages 2–7. The detector uses the same fixed thresholds for all three dense policies. Four-command and continuous replanning use the same action checkpoints without a detector.

![Final hold success on all matched starts](recovery-cpu/benchmark.png)

Clean, pulse and recovery columns use the [common metric definitions](#metrics-and-comparison-rules), including holds that begin immediately after the first affected observation. The timing columns cover one-thread CPU replays of the first 12 pulse resets per seed, excluding rendering and physics.

| Controller and policy | Clean /300 | Pulse /300 | Recovered /300 | Median recovery ms | CPU ms/episode | p95 ms/tick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense, parent | 193 | 61 | 62 | 80 | 21.36 | 0.83 |
| Dense, continued | 212 | 64 | 64 | 80 | 21.56 | 0.85 |
| Dense, recovery | 178 | 83 | 85 | 400 | 21.30 | 0.84 |
| Fixed-4, parent | 226 | 48 | 50 | 60 | 9.90 | 0.44 |
| Fixed-4, recovery | 227 | 71 | 77 | 320 | 9.95 | 0.45 |
| Continuous, parent | 157 | 81 | 93 | 320 | 20.97 | 0.48 |
| Continuous, recovery | 190 | 105 | 126 | 540 | 21.23 | 0.49 |

The table below gives differences in post-pulse final success. The 95% intervals resample complete resets 2,000 times after averaging across the three policy seeds. Gains and losses count matched outcomes that changed relative to the comparator.

| Recovery policy compared with | Gains | Losses | Difference (points) | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Dense parent | 46 | 24 | +7.33 | +1.00 to +13.33 |
| Dense continuation | 45 | 26 | +6.33 | +0.33 to +12.34 |
| Four-command parent | 44 | 21 | +7.67 | +2.00 to +13.67 |
| Continuous parent | 61 | 37 | +8.00 | +1.67 to +15.00 |

The dense policy's clean success difference was −5.00 points against its parent (−10.00 to +0.33) and −11.33 points against continued training (−16.00 to −6.67). Its post-pulse holds by seed changed from 22, 18 and 21 to 34, 28 and 21. Median final distance after the pulse fell from 54.01 to 42.70 mm. These comparisons condition on the three fitted policies.

The dense recovery policy interrupted 20 of 2,109 clean plans and detected 142 of 300 pulses within four observations, with median delay 40 ms. The parent interrupted 27 of 2,111 clean plans and detected 132 pulses. The recovery policy's 10th, 50th and 90th percentiles of signed lateral travel over four commands were 1.90, 35.34 and 57.06 mm. Contact can limit movement. A post-pulse hold can reflect resistance to the force or a corrective action. Median times among recoveries therefore compare different subsets of trials.

Continuous replanning achieved the highest post-pulse final success with the recovery policy (35.0%). Four-command replanning had the highest clean success (75.7%) and lowest measured inference cost among the recovery policies. The dense recovery controller showed no CPU cost advantage over continuous replanning. No timed replay tick exceeded 40 ms.

| Parent fails, recovery policy succeeds | Parent succeeds, recovery policy fails |
| --- | --- |
| ![Matched gain under dense monitoring](recovery-cpu/pulse-gain.gif) | ![Matched regression under dense monitoring](recovery-cpu/pulse-loss.gif) |

Each replay uses the lowest reset and then lowest policy seed with the indicated change in final outcome. The renderer reapplies the force and checks the recorded gripper and block positions to 1 μm. The pulse is identical within a pair. The policies can reach different states before it acts.

[Matched scores](recovery-cpu/test.json) · [CPU timing](recovery-cpu/latency.json) · [Replay metadata](recovery-cpu/examples.json) · [Test lock](recovery-cpu/test-lock.json)

### Iterative imitation

#### Expert reference and failure diagnosis

The scripted expert reached the final hold on 100/100 clean starts and 97/100 disturbed starts from the previous force benchmark (18000–18099). It used the same 50-command horizon and 50 N lateral pulse, with exact block coordinates. Repeating the deterministic expert for each fitted policy would duplicate observations. Its score measures feasibility with privileged state.

The prior recovery policy failed 195 of 300 continuous-replanning pulse trials. Replaying the saved commands reproduced the block trajectory within 10 nm. The diagnosis assigns one primary label per failure, in the following priority order.

| Diagnostic category | Cases | Operational test |
| --- | ---: | --- |
| Perception-sensitive | 36 | Replacing visual estimates with exact block coordinates throughout the episode yielded a final hold |
| Insufficient remaining time | 6 | Continuing the same visual policy for 15 extra commands yielded a final hold at command 65 |
| Incorrect approach | 47 | No block–finger contact occurred during the episode |
| Lost contact | 51 | Contact occurred before or during the pulse command and never resumed afterwards |
| Ineffective correction | 55 | Contact occurred, but the episode failed and met none of the preceding criteria |

These are diagnostic proxies. They do not uniquely identify causes. Before prioritization, ten failures recovered with extra time, 56 never touched the block and 62 lost contact. The exact-position intervention also reversed 27 successes, raising the net total from 105 to 114. Median per-episode median localization error across failures was 1.38 mm. No archived evaluation trajectory supplied training labels.

[Expert reference](robust-cpu/expert.json) · [Failure counts](robust-cpu/diagnosis.json) · [Per-trial flags](robust-cpu/diagnosis.csv)

#### Training and validation

The DAgger-style procedure collects three rounds of 192 fresh episodes each (20000–20575). Each round alternates clean and pulse trials and rotates the three source policies. The first round uses the prior recovery policies. Later rounds use the preceding round's aligned policies. The learner executes the first command of each predicted chunk until a seeded handoff. The handoff is drawn uniformly from ticks 4–43 on clean trials and from the first affected observation through tick 43 on pulse trials.

The scripted expert observes the learner states and supplies a label at every tick. Before takeover, only the immediate action is supervised. After takeover, all available commands up to eight enter the loss. Every round retains all previous queries and 400 successful clean demonstrations. Failed mixed rollouts also contribute expert labels. The encoder and dynamics remain frozen. No expert state or intervention metadata enter the policy.

The policy uses the original two 128-unit hidden layers and eight-command horizon. The input describes the gripper and its motion relative to the estimated block-to-goal direction. The network predicts actions in that frame. Training clips projected action components to the output range. This loses information for diagonal actions. A world command (1, 1) aligned at 45 degrees maps back to about (0.707, 0.707). Clipping affected 8,002 of 249,805 valid targets in the final mixed training set. Changing the output range would change the learning problem and require refitting. Deployment rotates predictions back to the world frame and clips normalized commands. The first round trains from scratch for 30 epochs with AdamW at 0.001. Subsequent rounds continue for 12 epochs each at 0.00045. Batch size is 256 and weight decay is 0.0001. The loss weights the first-step absolute error and the masked chunk mean equally. All policies use their final epoch.

The expert-only training control executes the expert throughout the same episodes with identical masks, initialization seeds, architecture and optimizer schedule. The history experiment uses the exact aggregated observations and labels from the aligned learner. Five additional inputs encode displacement from tick *t* − 4 to *t* − 1. The first available observation supplies missing history at reset.

<a id="development-checks"></a>

#### Validation and policy selection

All checks below use validation resets 21000–21015. Counts from different numbers of policy seeds have different denominators.

| Continuous controller | Clean holds | Pulse holds |
| --- | ---: | ---: |
| Prior recovery policy, seed 42 | 7/16 | 7/16 |
| First round, world coordinates, seed 42 | 0/16 | 0/16 |
| First round, aligned coordinates, seed 42 | 0/16 | 0/16 |
| Second round, aligned coordinates, seed 42 | 12/16 | 8/16 |
| Third round, aligned coordinates, three seeds | 48/48 | 42/48 |
| Third round, extended history, three seeds | 48/48 | 44/48 |
| Expert-only control, three seeds | 48/48 | 44/48 |

The expert's internal phase can lag a learner already descending behind the block. A separate first-round check advanced the teacher to descent when the gripper was low, behind and laterally aligned. This produced 16/16 clean and 15/16 pulse holds for seed 42. The main three-round comparison retains the original teacher, avoiding a change in labeling between rounds. The single-seed check is exploratory.

On identical expert validation trajectories, mean first-command absolute error changed from 0.0539 to 0.0538 during approach, 0.0254 to 0.0298 during contact, 0.0219 to 0.0238 during active pushing and 0.0840 to 0.0878 in the eight observations following the pulse. These subsets overlap. The history variant has 21,912 parameters against 21,272 in the aligned model.

The previous-policy contrast combines representation, new demonstrations, supervision masks, normalization and optimizer changes. Only the first round, one seed, compared world and aligned coordinates directly. Both scored zero. The test data do not establish an independent alignment effect.

The eight-command adaptive rule achieved 15/16 clean and 6/16 pulse holds for seed 42. The alternative caps execution at four commands. A threshold crossing during the first three commands interrupts the plan and starts eight ticks of continuous control. The controller then resumes four-command execution. Both use identical frozen single-model residual thresholds from the sparse monitoring experiment. The four-command version forecasts only the three eligible steps and suspends forecasts while replanning continuously. All frames remain available for replanning. The eight-command rule starts checking at age two and resumes normal monitoring immediately after a new plan. The four-command rule permits age-one alarms, accounting for 139 of 250 alarms on pulse trials. The cap, eligible ages, forecast horizon and alarm response all change. The earlier threshold scales were transferred without recalibration on these policies.

Across three seeds this rule achieved 45/48 clean and 40/48 pulse holds in validation. Fixed intervals of two and four achieved 45/48 and 36/48 pulse holds respectively. On 18 pulse replays, mean inference cost was 24.47 ms for the four-command adaptive rule, 27.81 ms for continuous and 22.74 ms for two-command execution. The fresh benchmark includes both adaptive rules and both history lengths.

[Training logs](robust-cpu/training.json) · [Validation](robust-cpu/validation.json) · [Phase errors](robust-cpu/history-errors.json) · [Pilot timing](robust-cpu/pilot-latency.json)

The final matched evaluation is presented at the beginning of this guide in [Robust policy results](#robust-policy-results).

#### Frozen-policy compute comparison

This separate experiment fixed the encoder, aligned round-three policies (42, 43, 44) and forward model 101. Clean Fixed-4 runs on resets 23000–23047 supplied the 99th percentile planar residual per fit and plan age, floored at 1 mm. At ages 1, 2 and 3 the thresholds in mm were (8.56, 14.96, 22.46), (8.63, 16.20, 23.61) and (11.08, 14.86, 22.47), respectively by fit.

On resets 24000–24023 we compared multipliers 0.8, 1 and 1.3, maximizing pulse holds with at least 90% clean holds and at most two clean alarms per 100 plans. The learned predictor selected 1 (68/72 clean, 65/72 pulse, 1.80 alarms per 100 clean plans). Extrapolating the last one-tick displacement also selected 1. No stationary-block setting met both constraints. We report its lowest-alarm setting (1.3) as exploratory.

We froze all schedules before testing on resets 25000–25099. Each column of outcomes covers 300 paired trials with the same final hold and 50 N pulse definitions as above. Of 9,000 records, 4,511 required simulation and 4,489 reused a trajectory only after all 50 commands matched exactly for the same reset, fit and condition. Timely counts episodes with an alarm during observations `k+1` through `k+4`. Unless specified, adaptive variants use the recalibrated detector at ages 1–3, a four-command cap and eight ticks of continuous control from the alarm.

| Schedule | Clean holds | Pulse holds | Timely | Pulse CPU ms/episode |
| --- | ---: | ---: | ---: | ---: |
| Fixed-8 | 264 | 68 | 0 | 6.69 |
| Fixed-4 | 276 | 219 | 0 | 12.65 |
| Fixed-2 | 291 | 263 | 0 | 24.79 |
| Continuous | 297 | 284 | 0 | 30.07 |
| Adaptive-4, inherited thresholds | 281 | 261 | 176 | 26.59 |
| Adaptive-4, recalibrated | 286 | 272 | 224 | 26.59 |
| Sparse, ages 1 and 3 | 287 | 276 | 212 | 22.92 |
| Age 1 only | 281 | 259 | 160 | 21.15 |
| Age 3 only | 281 | 252 | 173 | 16.95 |
| Immediate replan only | 282 | 243 | 227 | 26.41 |
| Four continuous ticks | 286 | 264 | 223 | 26.36 |
| Eight-command cap, ages 1–3 | 278 | 208 | 160 | 17.72 |
| Two-command cap, age 1 | 290 | 272 | 241 | 28.32 |
| Stationary block | 276 | 247 | 141 | 24.17 |
| Constant velocity | 284 | 242 | 59 | 23.81 |

**Compute.** We replayed each method's observations on the first 16 resets across all fits, with one warmed Ryzen 7 6800H CPU thread, two passes in randomized then reversed order, excluding simulation and rendering. Separate component timings for the inherited rule averaged 20.54 ms for perception, 4.04 for action generation, 2.61 for forecasting and 0.49 for residual checks per pulse episode. Sparse monitoring reduced mean frame encodes from 50 to 39.9 across all pulses. Prediction still recurses through age 2 to reach age 3.

**Paired effects.** We used 95% percentile intervals from 10,000 whole-reset resamples retaining all fits (seed 426), conditional on these weights. Sparse gained 4.3 percentage points over Fixed-2 on pulses [0.3, 8.3] and lost 1.3 on clean trials [−4.0, 1.3]. The pulse result was sensitive to the test (exact two-sided reset sign flip, p = 0.059). Mean pulse cost was 7.5% lower [−14.3%, +1.3%], under the 105% budget ceiling but outside the ±5% matching band. Against continuous control, sparse used 23.8% less time and scored −2.7 points [−6.0, 0.3].

At the same expected 22.92 ms pulse budget, choosing Fixed-2 on 84.6% of episodes and Fixed-4 otherwise gives 85.4% expected holds. Choosing continuous on 59.0% and Fixed-4 otherwise gives 85.8%. These are exploratory interpolations of measured costs and rates. Sparse scored 92.0%. The two cheaper residual references fell within 5% of Fixed-2 and both held less often.

Secondary pulse contrasts are descriptive. Recalibration gained 3.7 points [1.0, 6.7] over inherited thresholds but cost 7.3% more than Fixed-2. With the same checks and response, shortening the cap from eight to four gained 21.3 points [14.7, 28.3]. Eight continuous ticks gained 9.7 points [5.3, 14.0] over one immediate replan and 2.7 [−0.7, 6.0] over four ticks. Omitting the age-2 check changed success by +1.3 points [−0.3, 3.3].

**What the residual detects.** On identical Fixed-4 trajectories, the maximum threshold-normalized residual over the four-observation window separated pulses from clean trials (AUROC 0.979 [0.964, 0.990]) but weakly predicted failure among pulses (0.550 [0.462, 0.640], 4,000 reset resamples). It flagged 64/81 failures and 161/219 successes. The window was used only for scoring. Of 276 sparse pulse holds, 198 had timely alarms and 51 had no alarm at all. Final holds alone cannot establish alarm-driven recovery.

**Independent repeat.** Resets 26000–26099 used unchanged thresholds and 2,400 full simulations. A clock-based control replanned every three ticks except for continuous execution on ticks 16–34, covering all possible first affected observations and eight further ticks. It used the protocol's timing range on both clean and pulse trials without observing the event. Absolute CPU times varied between runs. Compare costs within each run.

| Schedule | Clean holds / 300 | Pulse holds / 300 | Pulse CPU ms/episode | Sparse minus schedule, pulse points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Sparse | 285 | 276 | 27.91 | |
| Fixed-2 | 288 | 275 | 30.32 | +0.3 [−3.3, 4.0] |
| Continuous | 297 | 282 | 38.28 | −2.0 [−6.0, 1.7] |
| Clock-based | 290 | 273 | 27.93 | +1.0 [−4.0, 5.7] |

Sparse used 8.0% less pulse CPU time than Fixed-2 [−12.7%, −3.2%]. Its first success advantage did not replicate. The clock-based rule matched mean cost within 0.1% and had similar outcomes. These results do not establish that prediction beats a simple schedule at comparable cost.

**Sparse Adaptive-4.** The production schedule uses the [frozen calibration](../configs/sparse.json) and stops forecasts at the last reachable check. Full simulations reproduced all 60,000 recorded sparse commands and all 1,200 outcomes across both partitions. The timings above come from the diagnostic schedules before terminal forecast trimming.

With the original fitted checkpoints and recovery manifest, run the two partitions separately. Use the same commands with `burst/3/aligned/burst/all` added to include the original Adaptive-4 reference in a fresh output directory.

```bash
python -m wam.robust_trials --root runs/robust-cpu --tag verified-sparse --split sparse sparse/3/aligned/sparse/all
python -m wam.robust_trials --root runs/robust-cpu --tag verified-replication --split replication sparse/3/aligned/sparse/all
```

## Reproduction workflow

Run commands from the repository root with the project environment active. A fresh clone does not include generated demonstrations, model checkpoints or raw run traces. The robust benchmark depends on these artifacts, so reproduce its prerequisites before starting it.

| Order | Workflow | Required inputs / purpose |
| ---: | --- | --- |
| 1 | [Runtime environment](#runtime-environment) | Python 3.12, project dependencies, software EGL and CPU or CUDA PyTorch |
| 2 | [Demonstration generation](#demonstration-generation) | Optional simulator and replay sanity check; the encoder launcher prepares the training splits separately |
| 3 | [Visual encoder training](#visual-encoder-training) | Generate encoder data splits and the frozen encoder checkpoint; requires CUDA |
| 4 | [Policy training and evaluation](#policy-training-and-evaluation) | Encoder checkpoint and training/validation demonstrations; full GPU policy benchmark |
| 5 | [Forward dynamics](#forward-dynamics) | Frozen encoder, demonstrations and eight-command policy; default GPU profile |
| 6 | [Reference adaptive benchmark](#running-the-benchmark) | GPU-trained encoder, policies and forward models; CPU evaluation and optional CUDA comparison |
| 7 | [Sparse monitoring benchmark](#reproducing-the-sparse-monitoring-experiment) | Same frozen models plus the reference decision data; efficient controller calibration and test traces |
| 8 | [Recovery benchmark](#reproducing-the-recovery-experiment) | Original demonstrations and frozen models; earlier efficient traces for the overlap audit when available |
| 9 | [Robust policy benchmark](#reproducing-the-optimization-experiments) | Demonstrations, recovery checkpoints and archived recovery test traces; final held-out comparison |

The CPU and GPU profiles are independent where the launchers provide separate output directories. Use the documented output suffix for experiments that support it. For earlier launchers requiring a fresh directory, move existing outputs aside instead of overwriting them. Follow the individual workflow notes below for resume behavior.

### Runtime environment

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

Run from the project root. Remove unrelated Python search paths with `unset PYTHONPATH` before installation. The launchers use the repository's `.venv/bin/python`. Resumable stages now check source and package versions and bind cached records to their filename and lock. Use a fresh suffix after changing inputs or code. Legacy caches cannot resume under the new checks. For the historical adaptive, efficient and recovery studies the repository supplies calibration decisions in `docs/adaptive-cpu/decision.json` and `docs/efficient-cpu/decision.json`. New local calibration runs do not automatically replace those decisions.

The Ubuntu CI environment uses `libegl1`, `libegl-mesa0` and `libgl1-mesa-dri`. The rendering variables must be set before importing MuJoCo. The collection option `--physics-only` disables the renderer and omits the images required for vision training and GIF replay.

GPU training requires a separate CUDA-enabled PyTorch installation in `.venv`. The command `python -m wam.device --require-cuda` verifies a tensor dot product and reads back the result. A failed check stops the CUDA workflow. Software EGL rendering is independent of the PyTorch device.

### Demonstration generation

The collector requires a new output directory. This example generates the four conditions for 50 starts, verifies paired recordings and replays the shift for seed 0.

```bash
python -m wam.collect --out data/reproduction --start 0 --count 50 --kinds clean shift loss occlusion
python scripts/audit_pilot.py data/reproduction
python -m wam.replay data/reproduction/000000-shift.npz recovery.gif
```

A single-start check uses `--count 1`. Replay applies the logged commands and verifies block and gripper positions to 1 micrometre at every observation. Tests cover repeatability on one installation. Package versions and rendering backends can affect numerical reproducibility. Generated data, checkpoints and local environments are excluded from Git.

### Visual encoder training

The launcher selects `.venv/bin/python` (Python 3.12 with CUDA-enabled PyTorch). It verifies a CUDA tensor operation and checks the installed project dependencies. Install the project and a compatible CUDA PyTorch build first. Rendering uses software EGL. Training and evaluation require CUDA.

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

### Policy training and evaluation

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

#### Training and execution

Only valid successful expert demonstrations contribute labels. The policy training set contained 400 clean and 153 corrective episodes for 27,650 training observations. A command window stops at an episode boundary or at the next injected shift. The recovery starts a new window. Learned actions never use the true block position or expert phase. The encoder is frozen, its outputs are cached for training and its checkpoint fingerprint is verified before evaluation.

The 12 inputs are the goal minus the visual estimate, gripper xy minus that estimate, gripper height, five frame-to-frame displacements and the goal. This transformation preserves the full state and goal. Training statistics normalize each channel. Both policies use two 128-unit ReLU layers, tanh commands, masked mean absolute error per window and AdamW. Checkpoints maximize clean rollout success with validation loss as a tie-breaker. The chunked model uses interval eight for checkpoint selection. The same weights drive every chunk interval. Continuous execution keeps only the first command.

Evaluation uses starts beginning at 5000, identical disturbances and the five-observation hold rule. An invalid shift for any method or training seed excludes that start from the entire shift comparison. Reported paired intervals resample reset seeds after averaging the differences across training seeds. Costs include preprocessing, encoding, transfers and policy execution. Per-tick timings include queue-only ticks. The 40 ms deadline and the mean continuous inference budget measured on clean validation starts are reported separately from success. Power settings and rendering backends may affect timing.

#### Outputs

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

### Forward dynamics

The [dynamics configuration](../configs/dynamics.toml) specifies the encoder training and validation splits, the epoch-21 encoder and the seed-42 eight-command policy. Both use the same frozen GPU-trained encoder and policy. Each profile trains its own forward models and generates its own trajectories. Use the matched comparison above for accuracy differences.

The command `bash scripts/dynamics.sh all` runs the following four stages in order.

```bash
bash scripts/dynamics.sh train
bash scripts/dynamics.sh trials
bash scripts/dynamics.sh eval
bash scripts/dynamics.sh report
```

The default profile requires CUDA. To reproduce the single-thread CPU measurements, run `bash scripts/dynamics.sh all cpu-reference`. Both profiles use the full experiment. Training requires a fresh run directory. Use fresh directories for recording and evaluation. Historical trials and scores must be kept separate. New evaluations save individual forecast latency measurements in `latency-ms.npz`.

See [Ensemble training](#ensemble-training) and [Physical prediction errors](#physical-prediction-errors) for the fitting procedure, baseline and evaluation results.

#### Run files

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

### Running the benchmark

The full profile uses policy training seeds 42–44. The smaller reference uses seed 42. Each tests 100 starts, four conditions and ten controllers. The CPU profile uses the same checkpoints as CUDA. With the prerequisite models in place, each command below creates a separate run.

```bash
bash scripts/adaptive.sh all cpu full
bash scripts/adaptive.sh all gpu full
```

The CPU launcher uses eight simulation workers by default. `WAM_WORKERS=1` selects serial execution. CUDA uses one worker and requires a successful GPU probe. To repeat an experiment in a new directory, prefix the command with `WAM_SUFFIX=-repeat`. The stage names are `calibrate`, `trials`, `score`, `latency` and `report`. After calibration, `bash scripts/adaptive.sh resume cpu full` preserves complete traces, checks the frozen manifest and decision hashes and regenerates missing trials with the original worker count. An incomplete calibration requires a fresh run directory.

#### Deployment timing

The deployment comparison replays each controller's recorded RGB frames, gripper positions and goals on both devices, using one frozen decision and identical checkpoints. It requires the complete source run. For a CPU source run the command is

```bash
bash scripts/adaptive.sh compare cpu full
```

The comparison uses the first 12 retained resets per condition and policy seed, with a warm-up replay for each controller. Timings include image conversion, transfers, encoding, monitoring, policy calls, forecasts and command dispatch at batch size one. CUDA synchronizes at both timing boundaries. Fixed controllers only encode frames needed for the next renewal. Replayed commands do not alter the recorded observations. Independent closed-loop runs can differ across devices, including the number of valid shifts.

Validation measures the live control loop serially. Parallel simulation timings include worker contention and remain in the trace summaries. Serial replay excludes rendering and physics. The validation measurements alone determine threshold eligibility.

#### Recorded outputs

Each `runs/adaptive-<device>-<profile>/` contains the following files.

| File | Contents |
| --- | --- |
| `manifest.json`, `calibration.csv` | Checkpoint hashes, partitions, device and per-age calibration observations |
| `validation.json`, `decision.json`, `test.json` | Validation timings and outcomes, eligibility, selected multiplier, scales and locked test configuration |
| `test/*.npz`, `episodes.csv` | Images, state, actions, timing samples, episode scores and adaptive detector traces. Alarm bits 1, 2 and 4 indicate residual, spread and stall |
| `results.json` | Matched scores, excluded resets, per-seed outcomes and paired differences |
| `latency*.npz`, `latency.json` | Single-device replay timings and summaries |
| `paired-latency*.npz`, `paired-latency.json` | CPU and CUDA timings, distribution summaries and CUDA-to-CPU ratios from the comparison command |
| `examples.json`, `shift-*.gif`, `benchmark.png` | Demonstration metadata, paired replays and performance comparison |

<a id="reproduction"></a>

### Reproducing the sparse monitoring experiment

The commands use the frozen GPU-trained checkpoints in `runs/encoder-42`, `runs/policy-gpu` and `runs/dynamics-gpu`. They run on CPU with one PyTorch thread per process.

```bash
bash scripts/efficient.sh pilot
bash scripts/efficient.sh validate
bash scripts/efficient.sh trials
bash scripts/efficient.sh report
```

The first command has no test partition. Validation creates a new run directory. To repeat an experiment, set a distinct `WAM_SUFFIX` for all commands. Test recording uses eight workers by default. To resume, repeat `trials` with the same `WAM_WORKERS` value. The recorder checks checkpoint hashes, locks the manifest and decision, and skips completed traces. The report reads all trials and times serial CPU replays.

| Partition | Policy seeds | Calibration resets | Validation resets | Test resets |
| --- | --- | --- | --- | --- |
| Pilot | 42 | 10000–10007 | 10100–10105 | None |
| Main experiment | 42–44 | 11000–11039 | 12000–12011 | 13000–13099 |

Warm-up uses reset 9999. Each policy and forecaster has its own age-specific residual scale, the 95th percentile on uninterrupted clean calibration plans with a 1 mm floor. The sparse variants reuse the corresponding dense scales. For each multiplier in {1, 1.5, 2, 3}, clean validation measures early replacements per plan. The smallest multiplier giving less than 2% for **both** dense forecasters applies to all four controllers. If none qualifies, the largest is diagnostic. Timing from parallel threshold screening is excluded.

Serial validation first measures the independent changes and then compares the combined variant with continuous replanning. The latter block sets the common episode allowance from clean continuous inference. The cost check applies separately to every condition, with a 40 ms p95 tick limit. The multiplier is fixed before this check. A failed cost check remains visible in the results.

Test cases match reset, goal, event time and shift vector across all methods and policy seeds. A shift that creates penetration anywhere in a matched set excludes that reset from the shift comparison only. The existing final hold, recovery, detection and discard definitions apply. Paired intervals resample complete resets after averaging differences across the three policies. The first 12 retained resets per condition supply serial timing replays. Parallel rollout timing has no role in the deployment comparison.

The local output directories are `runs/efficient-pilot` and `runs/efficient-full`. They contain the configuration and hashes, calibrated scales, clean screening trials, independent and combined validation trials and summaries. The full run also contains the test lock, compressed per-trial traces, `episodes.csv`, matched results and timing samples. A missing measurement on a skipped tick is stored as NaN.

<a id="reproduction-1"></a>

### Reproducing the recovery experiment

The commands reuse the original demonstrations in `data/encoder-v1` and frozen GPU-trained checkpoints. The legacy overlap audit also reads `runs/efficient-full` when its traces are available. Each command runs from the project root.

```bash
bash scripts/recovery.sh probe cpu
bash scripts/recovery.sh collect cpu
bash scripts/recovery.sh train cpu
bash scripts/recovery.sh control cpu
bash scripts/recovery.sh pilot cpu
bash scripts/recovery.sh test cpu
bash scripts/recovery.sh report cpu
```

The measured runs use `runs/recovery-cpu`. Use a new `WAM_SUFFIX` for repeated experiments. Repeating collection or evaluation resumes completed traces. The pilot and test lock files record the hashes of the model summaries and configuration. Training creates separate policy directories and refuses to replace existing weights. To fine-tune locally on CUDA, use `cuda` as the second argument throughout. This creates a separate run. Collection, simulation and serial deployment timing use CPU in both configurations.

### Reproducing the optimization experiments

The CPU runs use the existing demonstration directory, recovery checkpoints and archived recovery test traces. Set a fresh suffix to preserve existing outputs. The scripts use one PyTorch thread per worker. The default worker count is eight.

```bash
export WAM_SUFFIX=-repeat
bash scripts/robust.sh diagnosis
bash scripts/robust.sh first
bash scripts/robust.sh aggregate
bash scripts/robust.sh controls
bash scripts/robust.sh history
bash scripts/robust.sh adaptive
bash scripts/robust.sh test
bash scripts/robust.sh report
```

The main output is `runs/robust-cpu` plus the selected suffix. The expert-only and phase synchronization checks use `runs/robust-expert` and `runs/robust-sync` with that suffix. The suffix applies to these three outputs. The recovery source is a separate setting in [robust.toml](../configs/robust.toml). If using a suffixed recovery run, set that path before starting. The expert and sync lookups require the documented directory prefixes. Each round stores its own training inputs, model checkpoints and losses. Testing locks the validation summaries, controller list, thresholds and checkpoint hashes before recording any test trajectory. A repeated test command reuses completed traces.
