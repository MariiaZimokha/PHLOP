import glob, json
import numpy as np, pandas as pd
v=pd.read_parquet("tier3/video_tracks.parquet")
o=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("tier1/*_objs.parquet"))],ignore_index=True)
keys=["shard","scene","obj","frame"]
o=o[o.set_index(keys).index.isin(v.set_index(keys).index)]
d=v.merge(o[keys+["shape","speed","stored_lin","fd_speed"]],on=keys,how="left")
d=d.sort_values(["scene","obj","frame"]).reset_index(drop=True)
g=d.groupby(["scene","obj"])
d["dt"]=g["t"].diff()
ok=d.ja.gt(0)&d.va.gt(0)&((d.va-d.ja).abs()/d.ja.clip(lower=1)<0.3)
res={"rows":len(d),"scenes":int(d.scene.nunique()),"objects":int(d.groupby(["scene","obj"]).ngroups)}
res["valid_frames_share"]=float(ok.mean())
# 1) JSON polygon centroid vs video centroid (px)
e=np.hypot(d.jcx-d.vcx,d.jcy-d.vcy)
res["json_vs_video_centroid_px_median"]=float(e[ok].median())
res["json_vs_video_centroid_px_p95"]=float(e[ok].quantile(.95))
# 2) per-scene px per metre from JSON centroid motion vs world xy motion
d["dpx_json"]=np.hypot(g["jcx"].diff(),g["jcy"].diff())
d["dpos"]=np.hypot(g["px"].diff(),g["py"].diff())
mv=ok&(d.dpos>0.01)&(d.dt>0)
ratio=(d.dpx_json/d.dpos)[mv]
scale=d.loc[mv].groupby("scene").apply(lambda x:(x.dpx_json/x.dpos).median(),include_groups=False)
res["px_per_m_scene_scale_quantiles"]={q:round(float(scale.quantile(p)),1) for q,p in [("p5",.05),("p50",.5),("p95",.95)]}
d["scale"]=d.scene.map(scale)
# 3) video-derived speed in m/s
d["dvpx"]=np.hypot(g["vcx"].diff(),g["vcy"].diff())
d["v_video"]=d.dvpx/d.scale/d.dt
d["jsonspeed_xy"]=d.speed
okv=ok&d.v_video.notna()&d.scale.notna()
res["video_speed_vs_json_speed_median_abs_err_m_s"]=float((d.v_video-d.speed).abs()[okv].median())
res["video_speed_vs_json_speed_corr"]=float(np.corrcoef(d.v_video[okv],d.speed[okv])[0,1])
# 4) labels vs video motion
d["video_moving"]=d.v_video>0.05
d["label_moving"]=d.stored_lin.ne("Stationary")
L=okv&d.stored_lin.notna()
res["labels_stationary_but_video_moving_share"]=float(((~d.label_moving)&d.video_moving)[L].mean())
res["labels_moving_but_video_stationary_share"]=float((d.label_moving&(~d.video_moving))[L].mean())
res["label_video_agreement"]=float(((d.label_moving)==(d.video_moving))[L].mean())
# within moving-ish frames only (video speed > 0.05 or JSON speed > 0.05)
mm=L&((d.v_video>0.05)|(d.speed>0.05))
res["label_video_agreement_moving_frames_only"]=float(((d.label_moving)==(d.video_moving))[mm].mean())
# friction stop vs video
res["stored_frames_with_Stationary_label_share"]=float((d.stored_lin.eq("Stationary"))[L].mean())
# speed-threshold sensitivity against video speed
for thr in [0.025,0.05,0.10]:
    pred=d.v_video>thr
    res[f"video_moving_share_at_thr_{thr}"]=float(pred[okv].mean())
res["stored_moving_share"]=float(d.label_moving[L].mean())
print(json.dumps(res,indent=2,default=float))
d.to_parquet("tier3/video_merged.parquet",index=False)
