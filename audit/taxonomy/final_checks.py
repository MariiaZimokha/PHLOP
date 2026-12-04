import glob, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
o=pd.concat([pd.read_parquet(f,columns=["shard","scene","obj","frame","t","pz","speed","stored_lin","stored_fric","stored_rot","shape"]) for f in sorted(glob.glob("tier1/*_objs.parquet"))],ignore_index=True)
res={}
below=o.pz<-0.05
res["object_frames_below_floor_share"]=float(below.mean())
sc=o.groupby(["shard","scene"]).agg(any_below=("pz",lambda x:(x<-0.05).any()))
res["scenes_with_any_object_below_floor_share"]=float(sc.any_below.mean())
f0=o[o.frame==0]
res["objects_below_floor_at_first_sample_share"]=float((f0.pz<-0.05).mean())
bf=o[below]
res["below_floor_labels_linear"]=bf.stored_lin.fillna("none").value_counts(normalize=True).round(4).to_dict()
res["below_floor_labels_friction"]=bf.stored_fric.fillna("none").value_counts(normalize=True).round(4).to_dict()
res["below_floor_speed_median"]=float(bf.speed.median())
res["above_floor_speed_median"]=float(o[~below].speed.median())
res["max_speed_observed_m_s"]=float(o.speed.max())
res["share_frames_speed_gt_10_m_s"]=float((o.speed>10).mean())

# video check on fixed-camera sample: image-space motion vs stored label
v=pd.read_parquet("tier3/video_tracks.parquet")
v=v.sort_values(["scene","obj","frame"]).reset_index(drop=True)
g=v.groupby(["scene","obj"])
for a in ["vcx","vcy","va","jcx","jcy","ja"]:
    pass
v["dvc"]=np.hypot(g["vcx"].diff(),g["vcy"].diff())
v["va_prev"]=g["va"].shift(1)
v["visible"]=(v.va>50)&(v.va_prev>50)&(((v.va-v.va_prev).abs()/v.va_prev.clip(lower=1))<0.2)
v["vis_jump"]=(v.vcx-g["vcx"].shift(1)).abs()
j=v.merge(o[["shard","scene","obj","frame","stored_lin","pz"]],on=["shard","scene","obj","frame"],how="left")
j=j[j.visible & j.stored_lin.notna()]
j["label_moving"]=j.stored_lin.ne("Stationary")
for thr in [1.0,3.0]:
    vm=j.dvc>thr
    res[f"video_motion_gt_{thr}px_vs_label"]={
        "frames":int(len(j)),
        "label_Stationary_but_image_moves":round(float((~j.label_moving & vm).sum()/max((~j.label_moving).sum(),1)),4),
        "label_moving_but_image_still":round(float((j.label_moving & ~vm).sum()/max(j.label_moving.sum(),1)),4),
        "agreement":round(float(((j.label_moving)==vm).mean()),4)}
res["visible_frames_share_of_video_sample"]=float(v.visible.mean())
print(json.dumps(res,indent=2,default=float))
