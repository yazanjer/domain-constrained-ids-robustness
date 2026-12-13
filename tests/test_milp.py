import sys, numpy as np, joblib
sys.path.insert(0,"src")
from cidsrobust.attacks.milp import trees_from_xgb, trees_from_rf, milp_attack, milp_batch
from cidsrobust.attacks.space import ZSpace
from cidsrobust.models import make_detector
from cidsrobust.schemas.synth_cic import synthetic_dataset
X,y,c,_=synthetic_dataset(3000,seed=3)
# add noise so the problem is not trivially separable
X=X*np.exp(0.3*np.random.default_rng(0).standard_normal(X.shape))
for m in ("xgb","rf"):
    det=make_detector(m,0,params=dict(n_estimators=50,max_depth=5)).fit(X[:2500],y[:2500])
    trees,base,strict=(trees_from_xgb if m=="xgb" else trees_from_rf)(det.model)
    Xt=X[2500:2520]
    # degenerate box -> MILP score must equal model score
    sc=[milp_attack(trees,base,strict,x,x,x,5)[1] for x in Xt]
    p=det.proba(Xt)
    ref=np.log(p/(1-p)) if m=="xgb" else p
    print(m,"max |milp score - model score| at x0:",np.max(np.abs(np.array(sc)-ref)))
    zs=ZSpace(X[:2500]); mal=X[2500:][y[2500:]==1][:20]
    for eps in (0.3,1.0):
        Xa,st=milp_batch(det,zs,mal,eps,time_limit=10,n_jobs=2)
        pa=det.proba(Xa); print(m,"eps",eps,"status",np.bincount(st),"detected before",(det.proba(mal)>=.5).mean(),"after",(pa>=.5).mean(),
              "max z-dist", np.abs(zs.to_z(Xa)-zs.to_z(mal)).max().round(3))
