import glob, json
import numpy as np
import pandas as pd

D = "/tmp/phlop-audit/tier1"
OUT = "/tmp/phlop-audit/report"
import os
os.makedirs(OUT, exist_ok=True)

o = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/*_objs.parquet"))], ignore_index=True)
c = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/*_colls.parquet"))], ignore_index=True)
o["scene_key"] = o["shard"] + "/" + o["scene"]
o = o.sort_values(["scene_key", "obj", "frame"]).reset_index(drop=True)

res = {}
res["n_scenes"] = int(o["scene_key"].nunique())
res["n_object_frames"] = int(len(o))
res["n_objects"] = int(o.groupby(["scene_key", "obj"]).ngroups)
res["n_collisions_checked"] = int(len(c))

# ---------------------------------------------------------------- replay agreement
def agree(a, b, mask=None):
    d = o if mask is None else o[mask]
    x = d[a].fillna("none").astype(str); y = d[b].fillna("none").astype(str)
    return float((x == y).mean()), int(len(d))

res["agree_linear"] = agree("stored_lin", "replay_lin")
res["agree_state"] = agree("stored_state", "replay_state")
res["agree_friction_cube"] = agree("stored_fric", "replay_fric", o.fric_applicable)
res["agree_rotation_ball"] = agree("stored_rot", "replay_rot", o.rot_applicable)
cs = c.copy()
cs["stored_one"] = cs["stored_all"].apply(lambda L: L[0] if len(L) else None)
res["agree_collision"] = float((cs["stored_one"].fillna("none") == cs["replay"].fillna("none")).mean())

# ---------------------------------------------------------------- label rates
lin = o["stored_lin"].fillna("none").value_counts(normalize=True)
res["linear_label_share"] = {k: round(float(v) * 100, 2) for k, v in lin.items()}
fr = o.loc[o.fric_applicable, "stored_fric"].fillna("none").value_counts(normalize=True)
res["friction_label_share_cubes"] = {k: round(float(v) * 100, 2) for k, v in fr.items()}
rot = o.loc[o.rot_applicable, "stored_rot"].fillna("none").value_counts(normalize=True)
res["rotation_label_share_balls"] = {k: round(float(v) * 100, 2) for k, v in rot.items()}

# ---------------------------------------------------------------- Friction Stop on resting objects
scene_max = o.groupby(["scene_key", "obj"])["speed"].max().rename("scene_max_speed")
o = o.join(scene_max, on=["scene_key", "obj"])
fa = o[o.fric_applicable].copy()
fs = fa["stored_fric"].eq("Friction Stop")
res["friction_stop_share_cubes"] = float(fs.mean())
never_moved = fa["scene_max_speed"] <= 0.05
res["never_moved_objectframes_cubes"] = float(never_moved.mean())
res["friction_stop_given_never_moved"] = float(fs[never_moved].mean())
res["friction_stop_given_moved"] = float(fs[~never_moved].mean())
res["friction_stop_on_cubes_that_never_moved_share_of_all_FS"] = float((fs & never_moved).sum() / max(fs.sum(), 1))
res["scenes_with_any_never_moving_cube"] = int(
    o[o.fric_applicable & (o.scene_max_speed <= 0.05)].scene_key.nunique())

# ---------------------------------------------------------------- velocity fidelity
o["fd_central"] = np.nan
g = o.groupby(["scene_key", "obj"])
nxt_pos = g["fd_speed"].shift(-1)  # placeholder to keep ordering
# central difference from positions: need positions; use fd_speed (one-sided) and speed
o["dv_fd"] = (o["speed"] - o["fd_speed"]).abs()
moving = o["speed"] > 0.05
res["median_abs_speed_minus_fd_m_s_all"] = float(o["dv_fd"].median())
res["median_abs_speed_minus_fd_m_s_moving"] = float(o.loc[moving, "dv_fd"].median())
res["share_frames_abs_diff_gt_0.05_m_s"] = float((o["dv_fd"] > 0.05).mean())

# ---------------------------------------------------------------- linear sensitivity
lin_cols = [c_ for c_ in o.columns if c_.startswith("lin_")]
lin_base = o["replay_lin"]
L = o[o.replay_lin.notna()]
sens = {}
for col in lin_cols:
    sens[col] = float((L[col].fillna("none") != L["replay_lin"].fillna("none")).mean())
res["linear_label_flip_rate_under_threshold_perturbation"] = {k: round(v * 100, 2) for k, v in sens.items()}

# how much of the moving set is borderline: speed within x2 of velocity threshold
res["share_moving_frames_speed_within_2x_vel_threshold"] = float(
    ((o.speed > 0.025) & (o.speed < 0.10)).mean())

# ---------------------------------------------------------------- friction sensitivity
fric_cols = [c_ for c_ in o.columns if c_.startswith("fric_")]
FA = o[o.fric_applicable]
res["friction_flip_rate_perturbed"] = {
    col: round(float((FA[col].fillna("none") != FA["replay_fric"].fillna("none")).mean()) * 100, 2)
    for col in fric_cols
}
sf = FA[FA["replay_fric"].eq("Sliding with Friction")]
res["sliding_label_align_value_quantiles"] = {
    q: round(float(sf["align_val"].quantile(p)), 3)
    for q, p in [("p5", .05), ("p50", .5), ("p95", .95)]
}
res["sliding_label_align_gt_0.9_share"] = float((sf.align_val > 0.9).mean())
res["sliding_label_accel_mag_quantiles"] = {
    q: round(float(sf["accel_mag"].quantile(p)), 3)
    for q, p in [("p5", .05), ("p50", .5), ("p95", .95)]
}
res["sliding_label_with_speed_gt_0.5_share"] = float((sf.speed > 0.5).mean())

# ---------------------------------------------------------------- rotation sensitivity (balls)
RB = o[o.rot_applicable]
res["rolling_labels_share_balls"] = RB["stored_rot"].fillna("none").value_counts(normalize=True).round(4).to_dict()
rot_cols = [c_ for c_ in o.columns if c_.startswith("rot_")]
res["rotation_flip_rate_perturbed"] = {
    col: round(float((RB[col].fillna("none") != RB["replay_rot"].fillna("none")).mean()) * 100, 2)
    for col in rot_cols
}

# ---------------------------------------------------------------- collisions
if len(cs):
    res["collision_class_share_default"] = cs["cls_default"].value_counts(normalize=True).round(4).to_dict()
    for n in ["lo", "hi"]:
        res[f"collision_class_flip_rate_{n}"] = float((cs[f"cls_{n}"] != cs["cls_default"]).mean())
    res["collision_ke_ratio_within_0.05_of_0.9_cut"] = float(((cs.ke_ratio - 0.9).abs() < 0.05).mean())
    res["collision_ke_ratio_within_0.05_of_0.5_cut"] = float(((cs.ke_ratio - 0.5).abs() < 0.05).mean())
    res["collision_ke_ratio_gt_1_share"] = float((cs.ke_ratio > 1.0).mean())
    res["collision_ke_ratio_gt_1.5_share"] = float((cs.ke_ratio > 1.5).mean())

# ---------------------------------------------------------------- write
with open(f"{OUT}/summary.json", "w") as f:
    json.dump(res, f, indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
o.drop(columns=["fd_central"], errors="ignore").to_parquet(f"{OUT}/objframes_merged.parquet", index=False)
cs.to_parquet(f"{OUT}/collisions.parquet", index=False)
