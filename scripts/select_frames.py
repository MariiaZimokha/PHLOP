"""Contact sheets for reviewing a scene before choosing which frames to annotate.

Writes one strip per scene to the working directory. The frames that end up in the
paper are produced by scripts/annotate_frames.py, which owns paper/figures/frames.

Run:  python3 scripts/select_frames.py
"""

import json

import cv2
import numpy as np

from annotate_frames import SCENES

SRC = "generated/paper_scenes"
REVIEW = "generated/paper_scenes"

WIDTH = 640  # output width in pixels


def load(scene, index):
    path = f"{SRC}/{scene}/frames/frame_{index:03d}.png"
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"missing {path}; run scripts/make_paper_scenes.py first")
    x0, y0, x1, y1 = SCENES[scene]["crop"]
    img = img[y0:y1, x0:x1]
    scale = WIDTH / img.shape[1]
    return cv2.resize(img, (WIDTH, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def main():
    for scene, config in SCENES.items():
        meta = json.load(open(f"{SRC}/{scene}/meta.json"))
        frames = []
        for i in [panel["frame"] for panel in config["panels"]]:
            img = load(scene, i)
            frames.append(img)
            labels = {
                oid: [l for t in od.get("taxonomy", []) for l in t.get("labels", [])]
                for oid, od in sorted(meta["frames"][i]["objects"].items())
            }
            print(f"{scene}_f{i:03d}.png  t={meta['frames'][i]['time']:.2f}s  {labels}")

        strip = np.hstack([np.pad(f, ((0, 0), (4, 4), (0, 0)), constant_values=255) for f in frames])
        cv2.imwrite(f"{REVIEW}/review_{scene}.png", strip)
        print()


if __name__ == "__main__":
    main()
