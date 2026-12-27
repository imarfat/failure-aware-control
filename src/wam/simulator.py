"""Privileged simulator interface for collection and evaluation only."""
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)


class Fetch:
    def __init__(self, task, *, render=True):
        self.task = task
        self.env = gym.make("FetchPush-v4", max_episode_steps=task["horizon"])
        base = self.env.unwrapped
        self.m, self.d = base.model, base.data
        self.m.site("target0").rgba[3] = 0
        # Visibility groups affect rendering only. Collision geometry remains active.
        self.options = mujoco.MjvOption()
        self.options.geomgroup[5] = 0
        for i, body_id in enumerate(self.m.geom_bodyid):
            name = self.m.body(body_id).name
            if name.startswith("robot0:") and "finger" not in name:
                self.m.geom_group[i] = 5
            elif "finger" in name:
                self.m.geom_rgba[i] = [.04, .20, .52, 1]
        self.m.mat("block_mat").rgba[:] = [.82, .18, .04, 1]
        self.m.mat("table_mat").rgba[:] = [.49, .53, .57, 1]
        # Observe transient contacts between camera frames. The pinned Gymnasium
        # environment normally calls mj_step(nstep=20) at this hook.
        self.interval_contact = False
        base._mujoco_step = self._instrumented_step
        self.block_geom = self.m.geom("object0").id
        self.fingers = {self.m.geom(f"robot0:{side}_gripper_finger_link").id
                        for side in ("l", "r")}
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [1.30, .75, .425]
        self.camera.azimuth = 90
        self.camera.elevation = -90
        self.camera.distance = task["camera_distance"]
        self.renderer = mujoco.Renderer(self.m, height=64, width=64) if render else None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def grip(self):
        return self.d.site("robot0:grip").xpos.copy()

    @property
    def block(self):
        return self.d.site("object0").xpos.copy()

    def reset(self, seed):
        self.interval_contact = False
        for attempt in range(512):
            obs, _ = self.env.reset(seed=seed if attempt == 0 else None)
            self.goal = obs["desired_goal"][:2].copy()
            delta = self.goal - self.block[:2]
            distance = np.linalg.norm(delta)
            if not self.task["min_distance"] <= distance <= self.task["max_distance"]:
                continue
            direction = delta / distance
            approach = self.block[:2] - .07 * direction
            # Reserve room for approaches and shifts in both directions.
            if all(np.all(abs(x - [1.30, .75]) <= [.17, .22])
                   for x in (self.block[:2], self.goal, approach)):
                return direction
        raise RuntimeError(f"No feasible start for seed {seed}")

    def step(self, action):
        if action.shape != (3,) or not np.all(np.abs(action) <= 1):
            raise ValueError("Expected normalized xyz command")
        self.env.step(np.append(action, np.float32(0)))
        mujoco.mj_forward(self.m, self.d)

    def shift(self, delta):
        """Translate the free joint without an extra physics step."""
        self.d.joint("object0:joint").qpos[:2] += delta
        mujoco.mj_forward(self.m, self.d)
        obj = self.m.geom("object0").id
        table = self.m.body("table0").id
        for contact in self.d.contact:
            a, b = contact.geom
            if obj in (a, b) and contact.dist < -1e-5:
                other = b if a == obj else a
                if self.m.geom_bodyid[other] != table:
                    return False
        return True

    def _instrumented_step(self, action):
        self.interval_contact = False
        for _ in range(self.env.unwrapped.n_substeps):
            mujoco.mj_step(self.m, self.d)
            self.interval_contact = self.interval_contact or self.touching()

    def touching(self):
        """Active geometric finger contact at the observation instant."""
        for contact in self.d.contact:
            a, b = contact.geom
            if contact.dist <= 0 and self.block_geom in (a, b):
                if a in self.fingers or b in self.fingers:
                    return True
        return False

    def frame(self):
        self.renderer.update_scene(self.d, camera=self.camera, scene_option=self.options)
        return self.renderer.render().copy()

    def pixel(self):
        # Top-down free camera, world +x to the right, +y up.
        dx, dy, dz = self.block - self.camera.lookat
        f = 32 / np.tan(np.deg2rad(self.m.vis.global_.fovy) / 2)
        return 31.5 + f * np.array([dx, -dy]) / (self.camera.distance - dz)
