# Failure-Aware Predictive Control for Robotic Manipulation

The visual imitation policy proposes a single action sequence. A separately trained, action-conditioned world model predicts the resulting motion. The controller uses prediction residuals to decide when to replan. It never searches over candidate actions or optimizes a reward through the predictor. Only the adaptive schedules run a forward model. The [original ensemble diagram](architecture.pdf) describes the earlier reference design.

## Sparse Adaptive-4 at 25 Hz

```mermaid
flowchart TD
    O["Store overhead RGB and gripper xyz"] --> G{"Reset, plan expiry or continuous tick?"}
    G -->|Yes| P["Encode missing current and previous states, plan eight commands"]
    G -->|No| Q{"Plan age 1 or 3?"}
    Q -->|No| E["Execute next queued command"]
    Q -->|Yes| R{"Visual residual above the age-specific limit?"}
    R -->|No| E
    R -->|Yes| B["Discard suffix and start eight single-command ticks"]
    B --> P
    T["Goal xy and previous state"] --> P
    P --> C{"Continuous tick or no remaining check?"}
    C -->|Yes| A["Execute first command"]
    C -->|No| F["Predict through the last reachable check"]
    F --> A
    F -. "Stored block forecasts" .-> R
    A --> S["Advance MuJoCo by 40 ms"]
    E --> S
    S --> O
```

The fixed camera produces 64 × 64 RGB frames with the arm hidden. The learned encoder estimates the block's planar position. The simulator supplies exact gripper xyz and goal xy. Contact flags, force onset, expert phase and true block position stay outside the learned controller. The simulator uses true block position to place the artificial mask in the earlier occlusion benchmark, so the mask's location can itself convey information.

| Component | Input and output | Trainable weights in the fitted network |
| --- | --- | ---: |
| [Visual encoder](../src/wam/vision.py) | RGB in [0, 1] to block xy in metres | 145,602 |
| [Short-history policy](../src/wam/robust_policy.py) | 12 standardized features to eight normalized xyz commands | 21,272 |
| [Forward model 101](../src/wam/dynamics.py) | State, increment and world-frame action to the next state increment | 5,381 |
| Adaptive-4 total | All weights frozen during evaluation | 172,255 |

The policy rotates the planar offset and motion into the estimated block-to-goal frame. It predicts actions in that frame and rotates them back for execution. Component clipping is lossy for diagonal commands. At exactly zero estimated goal distance the planar basis is zero. At reset, the previous state equals the current state.

The predictor starts from the five coordinates of the estimated state and its one-tick difference. Each recursive step uses the predicted increment, updated state and intended world-frame command. At ages 1 and 3 the [controller](../src/wam/robust_trials.py) compares visual block xy with forecast indices 0 and 2. It interrupts when the Euclidean residual exceeds the [fit-specific threshold](../configs/sparse.json), converted from millimetres to metres.

Age 2 is an intermediate prediction. The controller stores that frame and encodes it only if an age-3 alarm needs the preceding state. A plan starting at tick 48 forecasts only tick 49. Observation 50 is for scoring only.

An alarm at tick *t* starts eight first-command executions at *t* through *t* + 7. Forecasts and alarms are suspended for those eight commands. If the episode continues, tick *t* + 8 creates a normal plan and the next check is at *t* + 9. Without an alarm, a normal plan expires after four commands. A pulse applied during command *k* can first affect observation *k* + 1.

## Comparisons

| Controller | Renewal and monitoring |
| --- | --- |
| Original Adaptive-4 | Check ages 1–3 using three times the [earlier scales](efficient-cpu/decision.json), same four-command cap and eight-tick response |
| Adaptive-8 | Forecast eight steps with model 101, check ages 2–7, immediately restart a normal plan on alarm |
| Fixed-2, Fixed-4, Fixed-8 | Same short-history policy, predetermined renewal, no forecasts |
| Continuous | Replan at every observation, no forecasts |
| Continuous with longer history | Add five features from the state difference between *t* − 1 and *t* − 4, for 21,912 policy weights, no forecasts |
| Earlier reference adaptive controller | Three predictors, residual, disagreement and stall rules, earlier policy and different intervention protocol |

The [original benchmark](experiments.md#robust-policy-results) compared complete schedules. The [frozen-policy comparison](experiments.md#frozen-policy-compute-comparison) separately varied the cap, monitoring ages and alarm response.
