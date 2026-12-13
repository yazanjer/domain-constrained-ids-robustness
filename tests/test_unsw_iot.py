import sys, numpy as np
sys.path.insert(0,"src")
from cidsrobust.schemas.unsw import UNSWSchema, FEATURES as UF
from cidsrobust.schemas.ciciot import CICIoTSchema, FEATURES as IF
rng=np.random.default_rng(0); n=2000
S=UNSWSchema(); X=np.zeros((n,len(UF)))
c=lambda k,v: X.__setitem__((slice(None),S.idx(k)),v)
sp=rng.integers(2,60,n); dp=rng.integers(0,60,n); sb=sp*rng.integers(60,1400,n); db=dp*rng.integers(60,1400,n); dur=rng.uniform(0.01,30,n)
c('spkts',sp);c('dpkts',dp);c('sbytes',sb);c('dbytes',db);c('dur',dur);c('rate',(sp+dp-1)/dur);c('sload',8*sb*(sp-1)/(sp*dur))
c('dload',np.where(dp>0,8*db*(np.maximum(dp,1)-1)/(np.maximum(dp,1)*dur),0));c('smean',np.round(sb/sp));c('sinpkt',dur*1000/(sp-1)*rng.uniform(0.5,1,n))
c('state',rng.integers(0,5,n));c('sttl',rng.choice([254,62,31],n));c('dttl',rng.choice([252,29,0],n));c('ct_state_ttl',rng.integers(0,6,n))
for f in ['proto','service','dinpkt','dmean','ct_srv_src']: c(f,rng.integers(0,10,n))
print("UNSW calib",{k:v for k,v in S.calibrate(X).items() if v<1}, "disabled",S.disabled_rules)
E=S.edit_space.sample(n,rng); Xa=S.apply_edits(X,E); r=S.check(X,Xa); print("UNSW edits ok",r.ok.mean(),{k:round(v.mean(),3) for k,v in r.per_family.items()})
print("UNSW ttl changed frac",(Xa[:,S.idx('sttl')]!=X[:,S.idx('sttl')]).mean(), "zero-edit identity", np.abs(S.apply_edits(X,np.tile([0,60,0,0],(n,1)))-X).max())
Xr=np.maximum(X*(1+0.1*rng.standard_normal(X.shape)),0); print("UNSW noise ok",S.check(X,Xr).ok.mean())
S2=CICIoTSchema(); Y=np.zeros((n,len(IF))); s=lambda k,v: Y.__setitem__((slice(None),S2.idx(k)),v)
N=np.full(n,10.); avg=rng.uniform(60,800,n); sd=rng.uniform(0,300,n); s('Number',N);s('AVG',avg);s('Tot size',avg);s('Tot sum',avg*N);s('Min',avg-rng.uniform(0,59,n));s('Max',avg+rng.uniform(0,600,n))
s('Std',sd);s('Variance',sd**2);iat=rng.uniform(1e-4,0.05,n);s('IAT',iat);s('Rate',1/iat);s('Time_To_Live',rng.uniform(30,250,n))
print("IoT calib",{k:v for k,v in S2.calibrate(Y).items() if v<1})
E=S2.edit_space.sample(n,rng); Ya=S2.apply_edits(Y,E); r=S2.check(Y,Ya); print("IoT edits ok",r.ok.mean(),{k:round(v.mean(),3) for k,v in r.per_family.items()})
Yr=np.maximum(Y*(1+0.1*rng.standard_normal(Y.shape)),0); print("IoT noise ok",S2.check(Y,Yr).ok.mean())
from cidsrobust.attacks.resa import project_budget
for SS,XX in ((S,X),(S2,Y)):
    E=SS.edit_space.sample(n,rng); Ep=project_budget(SS,XX,E,0.2); print(SS.name,"projected overhead max",SS.overhead(XX,Ep).max().round(4))
