"""Closed-loop measurements on paired FetchPush starts."""
from time import perf_counter

import numpy as np
import torch

from .disturbances import Event

CONDITIONS = ("clean", "shift", "loss", "occlusion")


def rollout(env, cfg, controller, seed, kind, record=False):
    task, dist = cfg["task"], cfg["disturbance"]
    direction = env.reset(seed)
    event = Event.sample(dist, kind, seed, direction)
    controller.reset()
    valid, centre, at_contact = True, None, False
    blocks, grips, actions, frames = [], [], [], []
    timing = []
    for t in range(task["horizon"] + 1):
        begin = perf_counter()
        if t == event.k:
            at_contact = env.interval_contact or env.touching()
            if np.any(event.delta):
                valid = env.shift(event.delta)
            centre = env.pixel()
        blocks.append(env.block)
        grips.append(env.grip)
        render_start = perf_counter()
        image = env.frame()
        rendered = perf_counter()
        event.obscure(t, image, centre, dist["mask"])
        if record:
            frames.append(image)
        if t == task["horizon"]:
            break
        cuda = controller.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize()
        ready = perf_counter()
        command = controller.act(t, image, grips[-1], env.goal)
        if cuda:
            torch.cuda.synchronize()
        sent = perf_counter()
        action = event.apply(t, command)
        actions.append(action)
        stepping = perf_counter()
        env.step(action)
        end = perf_counter()
        timing.append([sent - ready, rendered - render_start, end - stepping, end - begin])
    blocks = np.array(blocks)
    distance = np.linalg.norm(blocks[:, :2] - env.goal, axis=1)
    on_table = np.all(abs(blocks[:, :2] - [1.30, .75]) <= [.25, .35]) and np.all(blocks[:, 2] > .39)
    success = valid and on_table and np.all(distance[-task["hold"]:] <= task["tolerance"])
    result = dict(seed=seed, kind=kind, valid=bool(valid), success=bool(success),
                  final_mm=float(distance[-1] * 1000), calls=controller.calls,
                  encodes=controller.encodes, k=event.k, contact=bool(at_contact),
                  discarded=(controller.policy.horizon - controller.interval) *
                  (controller.calls - 1), timing=np.asarray(timing) * 1000)
    if record:
        result.update(rgb=np.stack(frames), block=blocks, grip=np.array(grips),
                      goal=env.goal, applied=np.array(actions), distance=distance,
                      delta=event.delta)
    return result
