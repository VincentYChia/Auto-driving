"""The pool's labels against the human-path scores computed separately on the cluster; writes pool.ok only if they agree."""
import json, os, sys, numpy as np
d=sys.argv[1]; z=np.load(d+"/pool.npz"); h=json.load(open("hp_small.json")); s=[str(x) for x in z["sources"]]; t=z["tokens"]; nc,src,tok=z["nc"],z["source"],z["token"]
err=float(np.isnan(nc).mean()); res={"paths":len(nc),"error_share":err}; ok=err<0.001 and len(nc)>6e6
for name,k in (("rule:human_x1",0),("rule:cv",1)):
    m=src==s.index(name); a=nc[m]; b=np.array([h[str(t[i])][k] for i in tok[m]]); agree=float(((a<1)==(b<1)).mean())
    res[name]={"n":int(m.sum()),"agree":agree,"pool_collisions":int((a<1).sum()),"cluster_collisions":int((b<1).sum())}; ok&=agree>0.995
print(json.dumps(res,indent=1)); print("OK" if ok else "FAILED")
if ok: open(d+"/pool.ok","w").write(json.dumps(res))
sys.exit(0 if ok else 1)
