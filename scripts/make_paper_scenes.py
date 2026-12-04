"""Render a few fresh PHLOP scenes for the paper figures.

Runs the real generator (MuJoCo + taxonomy annotation), so each scene produces the
same artefacts as a dataset sample: an mp4, a ``meta.json`` with per-frame, per-object
taxonomy labels and attributes, and the generated question/answer set.

Frames are then extracted from the mp4 as individual PNGs, which is what a model
actually sees, and what the paper figure is built from.

Run:  python3 scripts/make_paper_scenes.py [scene ...]
Output: generated/paper_scenes/<scene>/
"""

import json
import os
import random
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

from phlop.annotator import Annotator
from phlop.question_answer import QuestionAnswers
from phlop.simulator import Simulation
from phlop.utils import save_file, set_physics_properties, set_position_and_velocity
from phlop.world.floor import Floor
from phlop.world.light import Light
from phlop.world.object import Object

OUT = "generated/paper_scenes"
SEED = 20260910
WIDTH, HEIGHT = 1024, 768
FPS = 25

# Every scene in the dataset draws its own world, so the figure scenes draw theirs
# the same way: the floor and the lighting rig come from the generator's own
# samplers under a per-scene seed, not from values written here. Floor appearance is
# tied to friction in Floor.get_visual_properties -- a slick floor comes out bright
# and glossy, a grippy one dark and matte -- so the two scenes differ in look for a
# physical reason. Only the camera is pinned, because the objects are a few
# centimetres across and the framing has to be reliable.
def draw_floor(seed, grip):
    """Sample a floor whose static friction lands in ``grip``.

    MuJoCo combines contact friction by taking the maximum of the two geoms, so
    the floor sets the effective grip no matter what an object asks for.
    """
    random.seed(seed)
    ground = Floor()
    for _ in range(10000):
        settings = ground.get_settings()
        if grip[0] <= float(settings["friction"].split()[0]) <= grip[1]:
            return settings
    raise SystemExit(f"no floor sampled with friction in {grip}")


def draw_lights(seed, count):
    random.seed(seed)
    return Light(min_distance=0.8).get_settings(count)


def camera(distance=1.25, azimuth=90.0, elevation=-18.0, lookat=(0.0, 0.0, 0.04)):
    return {
        "mode": 0,
        "init": {
            "lookat": list(lookat),
            "azimuth": azimuth,
            "elevation": elevation,
            "distance": distance,
        },
        "limits": {"az_range": (-180, 180), "el_range": (-89, -2), "dist_range": (0.3, 12.0)},
    }


obj = Object()


def spec(shape, material, mode, velocity, angular_velocity, elasticity, friction, x=None, y=None):
    data = obj.get_object(shape=shape, material=material)
    data["mode"] = mode
    data = set_physics_properties(data)
    data = set_position_and_velocity(data)
    data["velocity"] = velocity
    data["angular_velocity"] = angular_velocity
    data["elasticity"] = elasticity
    data["friction"] = str(friction)  # the question generator parses this as a string
    if x is not None:
        data["init_position_x"] = x
    if y is not None:
        data["init_position_y"] = y
    return data


# Motion runs along +x, which crosses the frame for these cameras, so the objects stay
# a constant size instead of receding.
def simple():
    """Two objects, one light: a cube slides in and stops beside a block.

    The slide is kept to about a third of a metre so the camera can sit close and
    the objects stay large in frame.
    """
    return [
        spec("cube", "metal", "sliding", [0.9, 0, 0], [0, 0, 0], 0.1, 0.06, -0.30, -0.07),
        spec("block", "wood", "stationary", [0, 0, 0], [0, 0, 0], 0.1, 0.8, 0.26, 0.16),
    ]


def complex_scene():
    """Five objects of four shapes under three lights, with a head-on collision.

    The striker is launched in rolling contact along y=0; the other objects sit off
    that line, so they stay in shot as distractors without being hit.
    """
    speed = 0.8
    striker = spec("ball", "plastic", "collision", [speed, 0, 0], [0, 0, 0], 0.1, 0.4, -0.34, 0.0)
    striker["angular_velocity"] = [0, speed / striker["dimensions"]["radius"], 0]
    return [
        striker,
        spec("ball", "rubber", "collision", [0, 0, 0], [0, 0, 0], 0.1, 0.5, 0.02, 0.0),
        spec("cube", "wood", "stationary", [0, 0, 0], [0, 0, 0], 0.1, 0.8, -0.20, 0.28),
        spec("cylinder", "metal", "stationary", [0, 0, 0], [0, 0, 0], 0.1, 0.7, 0.28, 0.22),
        spec("block", "glass", "stationary", [0, 0, 0], [0, 0, 0], 0.1, 0.6, -0.02, -0.26),
    ]


# Each scene draws its own world: cast, floor, lighting rig and camera. The seeds
# are the draws kept for the figure; any other seed gives a different-looking world.
SCENES = {
    "simple": {
        "objects": simple,
        "camera": camera(distance=0.92, azimuth=90, elevation=-15, lookat=(-0.01, 0.0, 0.05)),
        "floor": draw_floor(seed=7, grip=(0.05, 0.15)),
        "lights": draw_lights(seed=7, count=1),
        "duration": 3,
    },
    "complex": {
        "objects": complex_scene,
        "camera": camera(distance=1.05, azimuth=66, elevation=-28, lookat=(0.0, 0.0, 0.06)),
        "floor": draw_floor(seed=23, grip=(0.85, 0.95)),
        "lights": draw_lights(seed=19, count=3),
        "duration": 3,
    },
}


def dump_frames(video_path, out_dir, every=1):
    """Write individual PNG frames, as sampled from the delivered mp4."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    kept, index = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % every == 0:
            path = f"{out_dir}/frame_{index:03d}.png"
            cv2.imwrite(path, frame)
            kept.append(path)
        index += 1
    cap.release()
    return index, kept


def main():
    wanted = sys.argv[1:] or list(SCENES)
    for name in wanted:
        if name not in SCENES:
            raise SystemExit(f"unknown scene {name!r}; choose from {list(SCENES)}")

        random.seed(SEED)
        np.random.seed(SEED)

        path = f"{OUT}/{name}/"
        os.makedirs(path, exist_ok=True)
        sim = Simulation(obj, annotator=Annotator(), width=WIDTH, height=HEIGHT)
        scene = SCENES[name]
        objects = scene["objects"]()
        print(
            f"[{name}] simulating {len(objects)} objects for {scene['duration']}s "
            f"under {len(scene['lights'])} light(s)"
        )
        out = sim.run_simulation(
            objects=objects,
            duration=scene["duration"],
            framerate=FPS,
            path=path,
            camera=scene["camera"],
            floor=scene["floor"],
            lights=scene["lights"],
        )

        questions = QuestionAnswers(out["file_path"]).get_questions_answers()
        save_file(f"{path}questions_answers.json", questions)

        total, kept = dump_frames(out["video_file"], f"{path}frames")
        meta = json.load(open(out["file_path"]))
        print(
            f"[{name}] {total} frames rendered, {len(kept)} written, "
            f"{len(questions)} questions, objects: "
            + ", ".join(
                f"{o['material']} {o['shape']} ({o['mass']:.2f} kg)" for o in meta["objects"]
            )
        )


if __name__ == "__main__":
    main()
