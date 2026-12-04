import glob, json
import numpy as np, pandas as pd
D="/tmp/phlop-audit/tier1"
o=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/*_objs.parquet"))],ignore_index=True)
o["sk"]=o.shard+"/"+o.scene
o=o.sort_values(["sk","obj","frame"]).reset_index(drop=True)
g=o.groupby(["sk","obj"])
for ax in ["px","py","pz"]:
    o[ax+"_n"]=g[ax].shift(-1); o[ax+"_p"]=g[ax].shift(1)
o["t_n"]=g["t"].shift(-1); o["t_p"]=g["t"].shift(1)
o["cd"]=np.sqrt(sum(((o[a+"_n"]-o[a+"_p"])/(o.t_n-o.t_p))**2 for a in ["px","py","pz"]))
o["vmag"]=np.sqrt(o.vx**2+o.vy**2+o.vz**2)
o["err"]=(o.vmag-o.cd).abs()
m=o.cd.notna()&o.vmag.notna()&(o.vmag>0.05)
s=o[m].copy()
s["ang_r"]=s.ang_speed*s.radius
print("corr(err, ang_speed) all moving:", round(np.corrcoef(s.err,s.ang_speed)[0,1],3))
for sh in ["cube","cylinder","ball"]:
    t=s[s["shape"]==sh]
    print(sh, "n",len(t), "share err>0.05", round((t.err>0.05).mean(),3), "corr(err,ang)", round(np.corrcoef(t.err,t.ang_speed)[0,1],3),
          "median err", round(t.err.median(),4), "median ang", round(t.ang_speed.median(),3))
# bins of angular speed
s["angbin"]=pd.cut(s.ang_speed,[0,0.5,1,2,5,1e9])
print(s.groupby("angbin",observed=True).agg(n=("err","size"),share_gt005=("err",lambda x:(x>0.05).mean()),med_err=("err","median")).round(3))
print("---- per-axis (moving frames)")
for a,pa in [("vx","px"),("vy","py"),("vz","pz")]:
    cdax=(o[pa+"_n"]-o[pa+"_p"])/(o.t_n-o.t_p)
    e=(o[a]-cdax).abs()[m]
    print(a, "median abs err", round(float(e.median()),4), "share>0.05", round(float((e>0.05).mean()),3))
# is the error sign-alternating frame to frame (jitter)?
o["ez"]=o.vz-(o.pz_n-o.pz_p)/(o.t_n-o.t_p)
o["ez_prev"]=g["ez"].shift(1) if False else o.groupby(["sk","obj"])["ez"].shift(1)
mm=o.ez.notna()&o.ez_prev.notna()&m
print("corr(ez_k, ez_{k-1})", round(float(np.corrcoef(o.ez[mm],o.ez_prev[mm])[0,1]),3))
# vertical velocity of balls: stored vz vs position z diff directly
b=o[m & (o["shape"]=="ball")]
print("ball median |vz|", round(float(b.vz.abs().median()),4), "median |horizontal v|", round(float(np.hypot(b.vx,b.vy).median()),4))
