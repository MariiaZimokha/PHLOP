"""Tier-1 audit: replay PHLOP taxonomy labels from stored states, per shard.

For every scene in every train shard:
  - read meta.json straight from the zip (no extraction to disk)
  - recompute linear / state / friction / rotational / collision labels with the
    repo's own PhysicsEngine + the same stateful logic as PhysicsTaxonomy
  - compare with the stored labels
  - recompute the same labels under perturbed thresholds (sensitivity)
  - write one parquet per shard
"""
import json
import math
import os
import sys
import zipfile
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "/Users/mariiaz/Marichka/code/PHLOP"
sys.path.insert(0, REPO)
from phlop.physics_engine import PhysicsEngine  # noqa: E402

RAW = Path("/tmp/phlop-audit/raw/data/train")
OUT = Path("/tmp/phlop-audit/tier1")
OUT.mkdir(parents=True, exist_ok=True)

BASE = PhysicsEngine()
# sensitivity variants: (name, kwargs)
VARIANTS = {
    "vel_x0.5": dict(velocity_threshold=0.025),
    "vel_x2": dict(velocity_threshold=0.10),
    "acc_x0.5": dict(acceleration_threshold=0.05),
    "acc_x2": dict(acceleration_threshold=0.20),
    "eps_x0.5": dict(epsilon=0.005),
    "eps_x2": dict(epsilon=0.02),
}
VARIANT_ENGINES = {k: PhysicsEngine(**v) for k, v in VARIANTS.items()}

ALIGN_CUTS = {"align_0.80": 0.80, "align_0.95": 0.95}
RATIO_CUTS = {
    "default": (0.9, 0.5),   # elastic cut, partially-inelastic cut (as in physics_engine.py)
    "lo": (0.85, 0.40),
    "hi": (0.95, 0.60),
}


def parse_friction(f):
    if isinstance(f, (list, tuple)) and f:
        return float(f[0])
    if isinstance(f, (int, float)):
        return float(f)
    if isinstance(f, str):
        try:
            return float(f.split()[0])
        except (ValueError, IndexError):
            return 0.4
    return 0.4


def radius_of(obj):
    d = obj.get("dimensions", {}) or {}
    return d.get("radius", 0.1)


def label_map(tax_list):
    """Stored taxonomy list -> dict subcategory -> list of labels."""
    out = {}
    for t in tax_list or []:
        out.setdefault(t.get("subcategory"), []).extend(t.get("labels", []))
    return out


def first(d, key):
    v = d.get(key)
    return v[0] if v else None


def replay_scene(meta, shard, scene):
    objects = meta["objects"]
    frames = meta["frames"]
    geom_map = {int(k): v for k, v in meta["metadata"]["geom_id_to_obj_id"].items()}
    obj_by_id = {o["id"]: o for o in objects}
    ids = [o["id"] for o in objects]
    mu = {oid: parse_friction(obj_by_id[oid].get("friction", 0.4)) for oid in ids}
    mass = {oid: float(obj_by_id[oid].get("mass", 1.0)) for oid in ids}
    shape = {oid: obj_by_id[oid].get("shape", "") for oid in ids}
    rad = {oid: radius_of(obj_by_id[oid]) for oid in ids}

    motion_hist = {oid: deque(maxlen=5) for oid in ids}
    rows, coll_rows = [], []
    prev_pairs = set()
    prev = None  # previous frame dict
    for k, fr in enumerate(frames):
        t = fr["time"]
        dt = (t - prev["time"]) if prev is not None else None
        cur_pairs = set()
        for pr in fr.get("interactions") or []:
            cur_pairs.add(tuple(sorted(pr)))

        # ---- collisions: replay on first appearance of a pair -----------
        if prev is not None:
            for pair in cur_pairs - prev_pairs:
                g1, g2 = pair
                if g1 == 0 or g2 == 0:
                    continue
                id1, id2 = geom_map.get(g1), geom_map.get(g2)
                if id1 is None or id2 is None:
                    continue
                v1p = prev["objects"].get(id1, {}).get("velocity") or []
                v2p = prev["objects"].get(id2, {}).get("velocity") or []
                v1c = fr["objects"].get(id1, {}).get("velocity") or []
                v2c = fr["objects"].get(id2, {}).get("velocity") or []
                if not (v1p and v2p and v1c and v2c):
                    continue
                m1, m2 = mass[id1], mass[id2]
                ke_pre = 0.5 * m1 * np.dot(v1p, v1p) + 0.5 * m2 * np.dot(v2p, v2p)
                ke_post = 0.5 * m1 * np.dot(v1c, v1c) + 0.5 * m2 * np.dot(v2c, v2c)
                ratio = float(ke_post / ke_pre) if ke_pre > 1e-9 else float("nan")
                replay_c = BASE.detect_collision(v1p, v2p, v1c, v2c, [1, 0, 0], m1=m1, m2=m2)
                # stored collision labels on this frame for object id1 (one entry per pair,
                # so the pair's label is whichever stored entry has the same object pair)
                stored_list = [
                    t_["labels"][0]
                    for t_ in (fr["objects"].get(id1, {}).get("taxonomy", []) or [])
                    if t_.get("subcategory") == "Collision" and t_.get("labels")
                ]
                # spin-inclusive KE ratio (isotropic inertia only: ball and cube)
                def inertia(oid):
                    m = mass[oid]
                    if shape[oid] in ("ball", "sphere"):
                        return 0.4 * m * rad[oid] ** 2
                    if shape[oid] == "cube":
                        side = obj_by_id[oid].get("dimensions", {}).get("side", 0.05)
                        return m * side ** 2 / 6.0
                    return None

                def spin_ke(oid, state):
                    I = inertia(oid)
                    w = state["objects"].get(oid, {}).get("angular_velocity") or []
                    if I is None or not w:
                        return None
                    return 0.5 * I * float(np.dot(w, w))

                sp = [spin_ke(id1, prev), spin_ke(id2, prev)]
                sc = [spin_ke(id1, fr), spin_ke(id2, fr)]
                if None not in sp and None not in sc:
                    ke_pre_s = ke_pre + sum(sp)
                    ke_post_s = ke_post + sum(sc)
                    ratio_spin = float(ke_post_s / ke_pre_s) if ke_pre_s > 1e-9 else float("nan")
                else:
                    ratio_spin = float("nan")
                row = dict(
                    shard=shard, scene=scene, frame=k, g1=g1, g2=g2, id1=id1, id2=id2,
                    shape1=shape[id1], shape2=shape[id2], m1=m1, m2=m2,
                    ke_ratio=ratio, ke_ratio_spin=ratio_spin, stored_all=stored_list, replay=replay_c,
                )
                if not math.isnan(ratio_spin):
                    row["cls_spin"] = ("Elastic" if ratio_spin > 0.9 else
                                       "Partially" if ratio_spin > 0.5 else "Highly")
                for n, (e_cut, p_cut) in RATIO_CUTS.items():
                    if not math.isnan(ratio):
                        row[f"cls_{n}"] = ("Elastic" if ratio > e_cut else
                                           "Partially" if ratio > p_cut else "Highly")
                coll_rows.append(row)
        prev_pairs = cur_pairs

        # ---- per-object labels --------------------------------------------
        for oid in ids:
            o = fr["objects"].get(oid, {})
            v = o.get("velocity") or []
            w = o.get("angular_velocity") or []
            p = o.get("position") or []
            sl = label_map(o.get("taxonomy"))
            stored_lin = first(sl, "Linear Motion")
            stored_state = first(sl, "Motion Change")
            stored_rot = first(sl, "Rotational Motion")
            stored_fric = first(sl, "Friction")

            speed = float(np.linalg.norm(v)) if v else float("nan")
            angsp = float(np.linalg.norm(w)) if w else float("nan")
            fd = float("nan")
            if prev is not None and v and p:
                pp = prev["objects"].get(oid, {}).get("position") or []
                if pp and dt and dt > 0:
                    fd = float(np.linalg.norm(np.array(p) - np.array(pp)) / dt)

            pos_now = list(p) if p else [float("nan")] * 3
            r = dict(shard=shard, scene=scene, frame=k, t=t, dt=dt if dt else float("nan"),
                     obj=oid, shape=shape[oid], mass=mass[oid], mu=mu[oid], radius=rad[oid],
                     px=pos_now[0], py=pos_now[1], pz=pos_now[2],
                     vx=v[0] if v else float("nan"), vy=v[1] if v else float("nan"),
                     vz=v[2] if v else float("nan"),
                     speed=speed, ang_speed=angsp, fd_speed=fd,
                     stored_lin=stored_lin, stored_state=stored_state,
                     stored_rot=stored_rot, stored_fric=stored_fric,
                     replay_lin=None, replay_state=None, replay_rot=None, replay_fric=None,
                     rot_applicable=False, fric_applicable=False)

            pv = prev["objects"].get(oid, {}).get("velocity") if prev is not None else None
            if prev is not None and v and pv and dt:
                # linear
                cur_motion = BASE.detect_linear_motion(pv, v, dt)
                r["replay_lin"] = cur_motion
                for vn, eng in VARIANT_ENGINES.items():
                    r[f"lin_{vn}"] = eng.detect_linear_motion(pv, v, dt)

                # state transition (mirrors PhysicsTaxonomy.detect_state_transitions)
                prev_motion = motion_hist[oid][-1] if motion_hist[oid] else None
                prev_mapped = None
                if prev_motion:
                    if prev_motion == "Stationary":
                        prev_mapped = "Stationary"
                    elif prev_motion in ("Constant Velocity", "Accelerating", "Decelerating"):
                        prev_mapped = "Moving"
                st = ""
                if prev_mapped == "Moving" and cur_motion == "Decelerating":
                    st = "Moving to Stopping"
                elif prev_mapped == "Stationary" and cur_motion in ("Accelerating", "Constant Velocity"):
                    st = "Stationary to Moving"
                r["replay_state"] = st or None
                if cur_motion:
                    motion_hist[oid].append(cur_motion)

                # friction (balls and non-upright cylinders are skipped in the pipeline;
                # cylinder uprightness needs the MuJoCo model, so we only replay cubes/boxes)
                shp = shape[oid]
                if shp not in ("ball", "cylinder"):
                    acc = (np.array(v) - np.array(pv)) / max(dt, 1e-6)
                    fe = BASE.detect_friction_event(v, acc, mu[oid])
                    r["replay_fric"] = fe
                    r["fric_applicable"] = True
                    accel_mag = float(np.linalg.norm(acc))
                    r["accel_mag"] = accel_mag
                    r["align_val"] = float(np.dot(v, acc) < 0) * accel_mag * mu[oid] * 9.81
                    for an, cut in ALIGN_CUTS.items():
                        r[f"fric_{an}"] = (
                            "Friction Stop" if (speed <= BASE.velocity_threshold and accel_mag <= BASE.acceleration_threshold * 1.5)
                            else ("Sliding with Friction" if (speed > BASE.velocity_threshold and np.dot(v, acc) < 0 and r["align_val"] > cut) else None)
                        )
                    for vn, eng in VARIANT_ENGINES.items():
                        r[f"fric_{vn}"] = eng.detect_friction_event(v, acc, mu[oid])

                # rotational (only ball/sphere replayable without MuJoCo)
                if shp in ("ball", "sphere") and w:
                    r["replay_rot"] = BASE.detect_rotational_motion(w, v, rad[oid])
                    r["rot_applicable"] = True
                    for vn, eng in VARIANT_ENGINES.items():
                        r[f"rot_{vn}"] = eng.detect_rotational_motion(w, v, rad[oid])
            rows.append(r)

        prev = fr

    return rows, coll_rows


def process_shard(zip_path):
    shard = Path(zip_path).stem
    out_objs = OUT / f"{shard}_objs.parquet"
    out_colls = OUT / f"{shard}_colls.parquet"
    if out_objs.exists() and out_colls.exists():
        return shard, "cached"
    rows, colls, n_scenes, errs = [], [], 0, 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith("/meta.json"):
                continue
            scene = name.split("/")[-2]
            try:
                meta = json.loads(z.read(name))
                r, c = replay_scene(meta, shard, scene)
                rows.extend(r)
                colls.extend(c)
                n_scenes += 1
            except Exception as e:  # keep going; count failures
                errs += 1
                print(f"[{shard}/{scene}] error {type(e).__name__}: {e}", flush=True)
    pd.DataFrame(rows).to_parquet(out_objs, index=False)
    pd.DataFrame(colls).to_parquet(out_colls, index=False)
    return shard, f"scenes={n_scenes} errs={errs} obj_rows={len(rows)} coll_rows={len(colls)}"


if __name__ == "__main__":
    zips = sorted(str(p) for p in RAW.glob("*.zip"))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if limit:
        zips = zips[:limit]
    print(f"{len(zips)} shards", flush=True)
    with Pool(processes=max(1, (os.cpu_count() or 4) - 1)) as pool:
        for shard, msg in pool.imap_unordered(process_shard, zips):
            print(shard, msg, flush=True)
    print("ALL DONE", flush=True)
