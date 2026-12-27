"""Re-simulate logged commands and show the actual recorded camera input."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .simulator import Fetch


def scene(renderer, env, camera, options):
    renderer.update_scene(env.d, camera=camera, scene_option=options)
    s = renderer.scene
    radius = env.task["tolerance"]
    mj.mjv_initGeom(s.geoms[s.ngeom], mj.mjtGeom.mjGEOM_CYLINDER,
                    np.array([radius, .001, 0]), np.r_[env.goal, .401],
                    np.eye(3).flatten(), np.array([.02, .52, .25, .75], dtype=np.float32))
    s.ngeom += 1
    return Image.fromarray(renderer.render())


def draw(view, record, t):
    image = Image.new("RGB", (736, 432), "#111d2b")
    image.paste(view, (16, 54))
    rgb = Image.fromarray(record["rgb"][t])
    image.paste(rgb.resize((192, 192), Image.Resampling.NEAREST), (520, 87))
    pen = ImageDraw.Draw(image)

    def label(x, y, text, size=16, colour="#e7edf3"):
        pen.text((x, y), text, font=ImageFont.load_default(size=size), fill=colour)

    k, kind = int(record["k"]), str(record["kind"])
    title = "Scripted expert"
    if "method" in record:
        title = {"BC": "Single-step BC", "Chunk-8": "Eight-step chunk",
                 "Chunk-1": "Continuous chunk"}.get(str(record["method"]), str(record["method"]))
    label(16, 14, "FetchPush   /   " + title, 21)
    label(520, 18, f"Seed {int(record['seed'])}    |    Step {t:02d}", 16)
    label(520, 57, "64 x 64 camera input", 17)
    label(520, 300, "Distance to goal", 15, "#a9bacd")
    label(520, 326, f"{1000 * record['distance'][t]:.0f} mm", 29)
    label(520, 370, "Green disk = goal", 14, "#70dfad")
    event = {"shift": "Lateral shift", "correction": "Lateral shift",
             "loss": "Command loss", "occlusion": "Camera mask",
             "explore": "Action noise", "clean": "Clean push"}[kind]
    if np.any(record["delta"]):
        event += f"  {1000 * np.linalg.norm(record['delta']):.0f} mm"
    if kind != "clean":
        event += f"   /   step {k}"
    label(16, 400, event, 16, "#ffaf76" if t >= k and kind != "clean" else "#e7edf3")
    if "method" in record and t == len(record["applied"]):
        won = bool(record["success"])
        label(520, 400, "Success" if won else "Failed hold", 16, "#70dfad" if won else "#ffaf76")
    else:
        label(520, 400, "0.5x speed", 14)
    return image


def replay(path, out):
    manifest = json.loads((path.parent / "manifest.json").read_text())
    with np.load(path) as data:
        record = dict(data)
    if "rgb" not in record:
        raise ValueError("Replay requires recorded frames")
    camera = mj.MjvCamera()
    camera.lookat[:] = [1.34, .73, .45]
    camera.distance, camera.azimuth, camera.elevation = .76, 235, -41
    options = mj.MjvOption()
    options.geomgroup[5] = 1
    frames = []
    with Fetch(manifest["config"]["task"], render=False) as env:
        env.reset(int(record["seed"]))
        env.m.mat("floor_mat").rgba[:] = [.09, .12, .17, 1]
        env.m.geom_rgba[env.m.geom_bodyid == env.m.body("robot0:mocap").id, 3] = 0
        env.m.tex_data[:] = np.tile([33, 48, 65], env.m.tex_data.size // 3)
        with mj.Renderer(env.m, width=480, height=336) as renderer:
            for t, block in enumerate(record["block"]):
                if t == record["k"] and np.any(record["delta"]):
                    env.shift(record["delta"])
                np.testing.assert_allclose(env.block, block, atol=1e-6, rtol=0)
                np.testing.assert_allclose(env.grip, record["grip"][t], atol=1e-6, rtol=0)
                frames.append(draw(scene(renderer, env, camera, options), record, t))
                if t < len(record["applied"]):
                    env.step(record["applied"][t])
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                   duration=[80] * (len(frames) - 1) + [900])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("gif", type=Path)
    args = parser.parse_args()
    replay(args.episode, args.gif)
