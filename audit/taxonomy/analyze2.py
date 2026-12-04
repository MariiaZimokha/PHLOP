import glob, json
import numpy as np, pandas as pd
D="/tmp/phlop-audit/tier1"
o=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/*_objs.parquet"))],ignore_index=True)
c=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/*_colls.parquet"))],ignore_index=True)
o["sk"]=o.shard+"/"+o.scene
o=o.sort_values(["sk","obj","frame"]).reset_index(drop=True)
g=o.groupby(["sk","obj"])
# central difference of positions at frame k: (p[k+1]-p[k-1])/(t[k+1]-t[k-1])
for ax in ["px","py","pz"]:
    o[ax+"_n"]=g[ax].shift(-1); o[ax+"_p"]=g[ax].shift(1)
o["t_n"]=g["t"].shift(-1); o["t_p"]=g["t"].shift(1)
dtc=(o.t_n-o.t_p)
cd=np.sqrt(sum(((o[a+"_n"]-o[a+"_p"])/dtc)**2 for a in ["px","py","pz"]))
o["cd_speed"]=cd
o["vmag"]=np.sqrt(o.vx**2+o.vy**2+o.vz**2)
ok=o.cd_speed.notna()&o.vmag.notna()
res={}
mv=ok&(o.vmag>0.05)
res["central_diff_median_abs_err_moving_m_s"]=float((o.vmag-o.cd_speed)[mv].abs().median())
res["central_diff_median_rel_err_moving"]=float(((o.vmag-o.cd_speed).abs()/o.vmag)[mv].median())
res["fwd_diff_median_rel_err_moving"]=float(((o.vmag-o.fd_speed).abs()/o.vmag)[mv].median())
res["central_share_abs_err_gt_0.05"]=float(((o.vmag-o.cd_speed).abs()>0.05)[ok].mean())
res["fwd_share_abs_err_gt_0.05"]=float(((o.vmag-o.fd_speed).abs()>0.05)[ok&o.fd_speed.notna()].mean())
# stationary-by-velocity but moving-by-position
res["stored_vel_below_0.05_but_central_diff_above_0.1"]=float(((o.vmag<=0.05)&(o.cd_speed>0.1))[ok].mean())
# friction: decel ratio for sliding labels
fa=o[o.fric_applicable & o.replay_fric.eq("Sliding with Friction")].copy()
fa["decel_ratio"]=fa.accel_mag/(fa.mu*9.81)
res["sliding_decel_over_mu_g_quantiles"]={q:round(float(fa.decel_ratio.quantile(p)),3) for q,p in [("p5",.05),("p25",.25),("p50",.5),("p75",.75),("p95",.95)]}
res["sliding_decel_within_0.5_to_2_mu_g_share"]=float(fa.decel_ratio.between(0.5,2).mean())
# friction stop: share of FS frames that really are at rest
fs=o[o.fric_applicable & o.replay_fric.eq("Friction Stop")]
res["friction_stop_frames_speed_le_0.05_share"]=float((fs.speed<=0.05).mean())
res["friction_stop_frames_with_speed_gt_0.05"]=int((fs.speed>0.05).sum())
# linear: how often Stationary while vel above 0.05 etc not needed
# collisions with spin
cs=c.copy()
cs["stored_one"]=cs.stored_all.apply(lambda L: L[0] if len(L) else None)
cs_s=cs[cs.ke_ratio_spin.notna()]
res["collisions_with_spin_available"]=int(len(cs_s))
res["collision_class_share_linear_only_on_spin_subset"]=cs_s.cls_default.value_counts(normalize=True).round(4).to_dict()
res["collision_class_share_spin_incl"]=cs_s.cls_spin.value_counts(normalize=True).round(4).to_dict()
res["collision_class_flip_when_spin_included"]=float((cs_s.cls_spin!=cs_s.cls_default).mean())
res["collision_spin_fraction_of_pre_ke_median"]=None
rt=cs_s.assign(sp=cs_s.ke_ratio_spin-cs_s.ke_ratio)
res["collision_ke_ratio_shift_spin_median"]=float(rt.sp.median())
res["collision_ke_ratio_shift_spin_p95_abs"]=float(rt.sp.abs().quantile(.95))
res["collision_shapes_pairs_ball_cube_share"]=float(((cs.shape1.isin(["ball","sphere","cube"]))&(cs.shape2.isin(["ball","sphere","cube"]))).mean())
print(json.dumps(res,indent=2,default=float))
