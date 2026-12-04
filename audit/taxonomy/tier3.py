"""Tier-3: check stored labels against motion visible in the segmentation video.

For sampled scenes:
  - decode simulation_objects_segmentation.mp4
  - colour of each object = median video colour inside its JSON polygon on frame 0
  - per frame: video centroid/area of that colour, and JSON polygon centroid/area
  - px->m scale per scene from JSON centroid motion vs JSON position motion
  - video-derived speed (m/s) = |d centroid_px| / scale / dt
"""
import json
import os
import random
import tempfile
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAW = Path("/tmp/phlop-audit/raw/data/train")
OUT = Path("/tmp/phlop-audit/tier3")
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1024, 768
COLOR_TOL = 30  # BGR L2 tolerance for lossy video colours


def polygon_mask(polys):
    m = np.zeros((H, W), np.uint8)
    for p in polys or []:
        pts = np.array(p, np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def centroid_area(mask):
    a = int(mask.sum())
    if a == 0:
        return np.nan, np.nan, 0
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean()), a


def process_scene(args):
    zip_path, scene_dir = args
    rows = []
    try:
        with zipfile.ZipFile(zip_path) as z:
            meta = json.loads(z.read(scene_dir + "meta.json"))
            tmp = tempfile.mkdtemp()
            mp4 = z.extract(scene_dir + "simulation_objects_segmentation.mp4", tmp)
        cap = cv2.VideoCapture(mp4)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        os.remove(mp4)
        scene = scene_dir.rstrip("/").split("/")[-1]
        shard = Path(zip_path).stem
        jf = meta["frames"]
        n = min(len(frames), len(jf))
        objs = [o for o in meta["objects"]]
        # colour per object from frame 0 polygons
        colours = {}
        for o in objs:
            oid = o["id"]
            m0 = polygon_mask(jf[0]["objects"].get(oid, {}).get("segment_polygons"))
            if m0.sum() < 40:
                continue
            px = frames[0][m0.astype(bool)]
            nonblack = px[px.sum(1) > 30]
            if len(nonblack) < 20:
                continue
            colours[oid] = np.median(nonblack, axis=0)
        # per-frame measurements
        for oid, col in colours.items():
            recs = []
            for k in range(n):
                fk = jf[k]
                jp = polygon_mask(fk["objects"].get(oid, {}).get("segment_polygons"))
                jcx, jcy, ja = centroid_area(jp)
                d = np.linalg.norm(frames[k].astype(np.float32) - col[None, None, :].astype(np.float32), axis=2)
                vm = (d < COLOR_TOL)
                vcx, vcy, va = centroid_area(vm)
                pos = fk["objects"].get(oid, {}).get("position") or [np.nan] * 3
                vel = fk["objects"].get(oid, {}).get("velocity") or [np.nan] * 3
                recs.append(dict(shard=shard, scene=scene, obj=oid, frame=k, t=fk["time"],
                                 jcx=jcx, jcy=jcy, ja=ja, vcx=vcx, vcy=vcy, va=va,
                                 px=pos[0], py=pos[1], pz=pos[2],
                                 vx=vel[0], vy=vel[1], vz=vel[2]))
            rows.extend(recs)
    except Exception as e:
        return [dict(error=f"{type(e).__name__}: {e}", scene=scene_dir)]
    return rows


if __name__ == "__main__":
    random.seed(0)
    fixed = json.loads(Path("/tmp/phlop-audit/fixed_scenes.json").read_text())  # (shard, scene_dir)
    by_shard = {}
    for shard, d in fixed:
        by_shard.setdefault(shard, []).append(d)
    tasks = []
    for shard in sorted(by_shard)[:40]:
        for d in random.sample(by_shard[shard], 2):
            tasks.append((str(RAW / f"{shard}.zip"), d))
    print(len(tasks), "scenes", flush=True)
    out = []
    with Pool(processes=max(1, (os.cpu_count() or 4) - 1)) as pool:
        for i, r in enumerate(pool.imap_unordered(process_scene, tasks)):
            out.extend(r)
            if i % 20 == 0:
                print(i, flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(OUT / "video_tracks.parquet", index=False)
    print("rows", len(df), "errors", int(df["error"].notna().sum()) if "error" in df else 0, flush=True)
    print("ALL DONE", flush=True)
