"""The pool's labels against the human-path scores computed separately on the cluster; writes pool.ok only if they agree.

The cluster scored the human path with its recorded headings; the pool scores every path from its x, y points, with
headings along the direction of travel, as every model plan is scored. The human path therefore passes if the labels
agree, or if every disagreeing scene is reproduced exactly by check_human_heading.py: recorded headings give the
cluster's label and derived headings give the pool's (plan change log, 2026-12-18). The constant-velocity path has
zero heading either way and must agree.
"""
import json, os, sys, numpy as np
d=sys.argv[1]; z=np.load(d+"/pool.npz"); h=json.load(open("hp_small.json")); s=[str(x) for x in z["sources"]]; t=z["tokens"]; nc,src,tok=z["nc"],z["source"],z["token"]
err=float(np.isnan(nc).mean()); res={"paths":len(nc),"error_share":err}; ok=err<0.001 and len(nc)>6e6
hc=os.path.join(d,"human_heading_check.json"); hc=json.load(open(hc)) if os.path.exists(hc) else None
for name,k in (("rule:human_x1",0),("rule:cv",1)):
    m=src==s.index(name); a=nc[m]; b=np.array([h[str(t[i])][k] for i in tok[m]]); agree=float(((a<1)==(b<1)).mean())
    r={"n":int(m.sum()),"agree":agree,"pool_collisions":int((a<1).sum()),"cluster_collisions":int((b<1).sum())}
    good=agree>0.995
    if name=="rule:human_x1" and not good and hc:
        dis=int(((a<1)!=(b<1)).sum()); x=hc["disagree"]
        good=(x["scenes"]==dis==x["scored"] and x["recorded_heading_matches_cluster"]==1.0 and x["derived_heading_matches_pool"]==1.0
              and hc["agree_sample"]["derived_heading_matches_pool"]==1.0)
        r["explained_by_heading"]=good; r["disagreeing_scenes"]=dis
    res[name]=r; ok&=good
print(json.dumps(res,indent=1)); print("OK" if ok else "FAILED")
if ok: open(d+"/pool.ok","w").write(json.dumps(res))
sys.exit(0 if ok else 1)
