"""Recheck the actual Phase04 constrained K-MSVDD witness/instances.
Unrestricted primal is a different track; see published Eq. (9),(12),(13).
"""
import hashlib,json
from fractions import Fraction as F
import numpy as np
from scipy.spatial.distance import cdist
from kernel_guarded import rbf_grids
from guarded import G
from pathlib import Path
records=list(map(json.loads,open("scip_kernel_full_results.jsonl")))
for i in range(0,len(records),2):
 a,b=records[i:i+2];assert a["dataset"]==b["dataset"] and a["origin"]==b["origin"] and a["sigma"]==b["sigma"] and a["C"]==b["C"] and a["p"]==b["p"]
 X=np.load(a["origin"]).T; n=len(X);C=F(str(a["C"]));Dlo,Dhi=rbf_grids(X,a["sigma"])
 masks=[int(s) for s in a["assignment_masks"]]; assert len(masks)==2 and not masks[0]&masks[1] and masks[0]|masks[1]==(1<<n)-1
 size=[s.bit_count() for s in masks];assert min(size)>=a["minimum_size"]==10
 ub=F(0);maxcap=F(0)
 for j,w in enumerate(a["beta_witnesses"]):
  ix,wg,den=w["indices"],w["weights"],w["denominator"];assert set(ix)=={k for k in range(n) if masks[j]>>k&1};assert sum(wg)==den and all(0<=F(v,den)<=C for v in wg)
  maxcap=max(maxcap,max(F(v,den) for v in wg));R=F(a["radii"][j]);ub+=R
  # Independently evaluate interval squared distances and slack, Fraction integer arithmetic.
  M=sum(int(Dlo[k,l])*u*v for k,u in zip(ix,wg) for l,v in zip(ix,wg))
  for k in ix:
   ds=F(sum(int(Dhi[k,l])*v for l,v in zip(ix,wg)),G*den)-F(M,2*G*den*den)
   ub+=C*max(F(0),ds-R)
 # implementation uses downward integer floor in pair term; exact numerator agrees or is outward.
 cert=F(a["upper_exact_numerator"],a["upper_exact_denominator"])
 assert ub<=cert and float(cert)<=a["primal"]+1e-12
 K=np.exp(-cdist(X,X,'sqeuclidean')/a["sigma"])
 print(json.dumps(dict(dataset=a["dataset"],C=str(C),n=n,sigma=a["sigma"],sizes=size,min_required=10,exact_mass=True,max_cap=str(maxcap),data_sha256=hashlib.sha256(Path(a["origin"]).read_bytes()).hexdigest(),kernel_sha256=hashlib.sha256(K.astype("<f8").tobytes()).hexdigest(),replayed_upper=float(ub),logged_upper=a["primal"],scip_lower=b["dual"],scip_upper=b["primal"],scip_status=b["status"],scip_warm=b["warm_admitted"])),flush=True)
# Fixture, exact rational radius candidate all breakpoints.
# 19 identical A, one B, D(A,B)=1; minimum-10 forces 9 A+1 B in mixed cluster.
# On t in [0,C], dA=t², dB=(1-t)²; objective at r=dA is t²+C*(1-2*t).
C=F(1,10);t=C;cost=t*t+C*(1-2*t)
assert cost==F(9,100)
print(json.dumps(dict(fixture="19A+1B, K_AB=.5, p=2, C=.1",unrestricted=0,restricted=str(cost))),flush=True)
