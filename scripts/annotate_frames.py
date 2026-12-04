"""Draw PHLOP's own annotations onto selected frames, one panel file per frame.

Each panel is written separately so the paper can lay the frames out itself. Every
mark comes from the scene's ``meta.json``: the box is the bounding box PHLOP stores
for that object at that frame, and the label is its taxonomy leaves, material, mass
and speed from the same record. Nothing here is drawn by hand.

Panels are sized to the width they occupy in the paper, so their text is set in real
points and needs no scaling at include time. Both scenes are cropped to the same
aspect ratio so their strips line up as equal-height rows.

Run:  python3 scripts/annotate_frames.py
Output: paper/figures/frames/*.pdf
"""

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SRC = "generated/paper_scenes"
OUT = "paper/figures/frames"

SHAPE_NAMES = {"ball": "sphere"}  # the generator's word, in the paper's vocabulary

MM = 1 / 25.4
PAGE = 178 * MM  # ICASSP text width, both columns
GUTTER = 1.2 * MM
FRAME = 2 * (1.0 + 0.15) * MM  # the \fbox drawn round each video in the paper
TILE_W = (PAGE - 2 * GUTTER - FRAME) / 3  # three frames across the page

LABEL_PT = 4.6
LEAD = 1.28  # line spacing, in multiples of the font size
CORNERS = ("bottom left", "top left", "bottom right", "top right")

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)

# Two scenes, drawn to show that each is its own world: the simple one holds two
# objects under a single light at eye level, the complex one five objects of four
# shapes under three lights from a raised, rotated camera. Crops are x0, y0, x1, y1
# in the 1024x768 render, and both are 2.56:1 so the two rows are the same height.
#
# The simple scene runs as plain frames; the complex one carries the stored record
# at three points, so the labels can be seen changing with the dynamics. Corners
# are chosen per frame to fall on empty floor. Labels are checked against
# meta.json when rendering, so a scene change cannot leave a stale caption behind.
SCENES = {
    "simple": {
        "crop": (100, 255, 840, 544),
        "panels": [{"frame": 0}, {"frame": 12}, {"frame": 27}],
    },
    "complex": {
        "crop": (45, 235, 1005, 610),
        "panels": [
            {
                "frame": 0,
                "objects": [
                    {
                        "id": "geom_obj0",
                        "corner": "top left",
                        "brief": True,
                        "labels": ["Accelerating", "Rolling Motion"],
                    },
                    {
                        "id": "geom_obj1",
                        "corner": "top right",
                        "brief": True,
                        "labels": ["Stationary"],
                    },
                ],
            },
            {
                "frame": 8,
                "objects": [
                    {
                        "id": "geom_obj0",
                        "corner": "bottom left",
                        "labels": ["Moving to Stopping", "Highly Inelastic Collision"],
                    },
                    {
                        "id": "geom_obj1",
                        "corner": "top right",
                        "labels": ["Stationary to Moving", "Highly Inelastic Collision"],
                    },
                ],
            },
            {
                "frame": 20,
                "objects": [
                    {
                        "id": "geom_obj0",
                        "corner": "bottom left",
                        "brief": True,
                        "labels": ["Constant Velocity", "Rolling Motion"],
                    },
                    {
                        "id": "geom_obj1",
                        "corner": "top right",
                        "brief": True,
                        "labels": ["Constant Velocity", "Rolling Motion"],
                    },
                ],
            },
        ],
    },
}


def load_frame(scene, index):
    img = cv2.imread(f"{SRC}/{scene}/frames/frame_{index:03d}.png")
    if img is None:
        raise SystemExit(f"missing frame {index} of {scene}; run make_paper_scenes.py")
    x0, y0, x1, y1 = SCENES[scene]["crop"]
    return cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def leaf_labels(record):
    return [label for tier in record.get("taxonomy", []) for label in tier["labels"]]


def annotation(meta, frame_index, target):
    """The stored box, label lines and colour for one annotated object."""
    spec = {o["id"]: o for o in meta["objects"]}[target["id"]]
    record = meta["frames"][frame_index]["objects"][target["id"]]

    missing = [l for l in target["labels"] if l not in leaf_labels(record)]
    if missing:
        raise SystemExit(
            f"f{frame_index}: {missing} not in the annotation for {target['id']} "
            f"(it has {leaf_labels(record)})"
        )
    (x0, y0), (x1, y1) = record["bbox"]
    if x1 <= x0 or y1 <= y0:
        raise SystemExit(f"f{frame_index}: {target['id']} has no stored bounding box")

    # Identity and speed are spelled out once, on the frame that gets the full
    # record; repeating them on every frame only crowds the labels that change.
    lines = [(label, True) for label in target["labels"]]
    if not target.get("brief"):
        speed = sum(c * c for c in record["velocity"]) ** 0.5
        shape = SHAPE_NAMES.get(spec["shape"], spec["shape"])
        lines.append((f"{spec['material']} {shape}, {spec['mass']:.2f} kg", False))
        lines.append((f"$v$ = {speed:.2f} m/s", False))
    colour = tuple(0.55 * float(c) for c in spec["visual"]["rgba"].split()[:3])
    return (x0, y0, x1, y1), lines, colour


def render(scene, meta, panel):
    index, width_in = panel["frame"], TILE_W
    crop = SCENES[scene]["crop"]
    img = load_frame(scene, index)
    px_h, px_w = img.shape[:2]

    fig_h = width_in * px_h / px_w
    fig = plt.figure(figsize=(width_in, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.set_xlim(0, px_w)
    ax.set_ylim(px_h, 0)
    ax.axis("off")

    # Points per pixel of the frame, so text can be placed in pixel coordinates.
    # The inset is a share of the panel rather than a fixed number of points: the
    # same 10pt that frames the wide panel would eat half of a strip frame.
    pt_per_px = 72 * width_in / px_w
    margin = 0.045 * px_h
    step = LABEL_PT * LEAD / pt_per_px
    swatch = LABEL_PT * 0.55 / pt_per_px

    # The clock takes whichever corner no label block wants, preferring the floor
    # at the bottom left, which is empty in both scenes.
    annotated = bool(panel.get("objects"))
    taken = {target["corner"] for target in panel.get("objects", [])}
    clock = next(c for c in CORNERS if c not in taken)
    ax.text(
        margin if clock.endswith("left") else px_w - margin,
        margin if clock.startswith("top") else px_h - margin,
        f"$t$ = {meta['frames'][index]['time']:.2f} s",
        fontsize=LABEL_PT if annotated else 3.8,
        color="#3a3a3a",
        va="top" if clock.startswith("top") else "baseline",
        ha="left" if clock.endswith("left") else "right",
    )

    for target in panel.get("objects", []):
        (x0, y0, x1, y1), lines, colour = annotation(meta, index, target)
        ax.add_patch(
            Rectangle(
                (x0 - crop[0], y0 - crop[1]),
                x1 - x0,
                y1 - y0,
                fill=False,
                lw=0.6,
                ec=colour,
                zorder=3,
            )
        )

        # Each label block sits in a corner clear of the objects. A swatch in the
        # box's colour ties the two together, which survives small panels better
        # than a leader line drawn across the scene.
        vertical, horizontal = target["corner"].split()
        on_left = horizontal == "left"
        text_x = margin + swatch * 1.7 if on_left else px_w - margin - swatch * 1.7
        first = margin + step if vertical == "top" else px_h - margin - step * (len(lines) - 1)
        for i, (text, strong) in enumerate(lines):
            ax.text(
                text_x,
                first + i * step,
                text,
                fontsize=LABEL_PT,
                color=colour if strong else "#2b2b2b",
                weight="bold" if strong else "normal",
                va="baseline",
                ha="left" if on_left else "right",
                zorder=4,
            )
        ax.add_patch(
            Rectangle(
                (margin if on_left else px_w - margin - swatch, first - swatch),
                swatch,
                swatch,
                facecolor=colour,
                edgecolor="none",
                zorder=4,
            )
        )

    tag = "annot" if annotated else "raw"
    stem = f"{OUT}/{scene}_f{index:03d}_{tag}"
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=900)
    plt.close(fig)
    print(f"  {stem}.pdf  ({width_in:.2f} x {fig_h:.2f} in)")


def main():
    for scene, config in SCENES.items():
        meta = json.load(open(f"{SRC}/{scene}/meta.json"))
        print(scene)
        for panel in config["panels"]:
            render(scene, meta, panel)


if __name__ == "__main__":
    main()
