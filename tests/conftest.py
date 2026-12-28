import numpy as np
import pytest


@pytest.fixture
def pulse_trace():
    # For seed 1 and an eastward goal, command 23 receives a northward pulse.
    # A dense monitor alarms at 23 (too early) and 25 (one affected tick late).
    block = np.tile([1.3, .75, .425], (51, 1))
    block[24:, 0] = 1.4
    age = np.array([0] + list(range(1, 9))*2 + list(range(1, 8)) + [1, 2]
                   + list(range(1, 9))*3)
    alarm = np.zeros(50, dtype=int)
    alarm[[23, 25]] = 1
    return {k: np.asarray(v) for k, v in dict(
        seed=1, fit=42, kind="pulse", method="Base-Dense", success=True, k=23, calls=8,
        encodes=50, discarded=7, final_mm=0., contact=False, lateral_mm=0., valid=True,
        block=block, goal=[1.4, .75], distance=[.1]*24+[0.]*27, age=age, alarm=alarm,
        rgb=np.zeros((51, 64, 64, 3), dtype=np.uint8), grip=np.zeros((51, 3)),
        applied=np.zeros((50, 3)), delta=np.zeros(2), force=[0., 50.],
        timing=np.zeros((50, 4))).items()}
