"""Weighted nested core lower preserves each original point's exact cap (not C
rescaled ad hoc); primal upper transferred into full feature-space with rational
centres, original per-point weighted slacks. Same NEW weighted objective."""
import numpy as np,math,time,json,concurrent.futures
from pathlib import Path
from fractions import Fraction as Fr
from heterocap_cert import Hetero,caps_from_prior,exact_pair
from guarded import G,up
from scipy.spatial.distance import cdist

def full_upper(g,core,r):
 den=g.den;B=[];sl=[];Rs=[];wits=[]
 for w,rr in zip(r['beta_witnesses'],r['radii']):
  ix=core[np.array(w['indices'],int)];a=np.array(w['weights'],np.int64);assert int(a.sum())==den;R=max(0,int(round(rr*G)));v=exact_pair(g.Dlo[np.ix_(ix,ix)],a);hi=g.Dhi[:,ix]@a;s=[max(0,int(t)*den-v-R*den*den)for t in hi];sl.append(s);bb=np.zeros(g.n);bb[ix]=a/den;B.append(bb);Rs.append(R);wits.append(dict(indices=ix.tolist(),weights=a.tolist(),denominator=den))
 slack=sum(int(q)*min(s[i]for s in sl)for i,q in enumerate(g.q));obj=Fr(sum(Rs),G)+g.B*Fr(slack,g.qsum*G*den*den);return obj,np.asarray(B),np.array(Rs)/G,wits

def run(X,C,sigma,limit=12):
 st=time.perf_counter();q,B,caps=caps_from_prior(X,C);g=Hetero(X,C,2,sigma,limit=limit,q=q);D=g.D;g.warm();ub=g.ub;lb=0.;best=(g.upper_exact,g.best[0],g.best[1],g.best[3]);logs=[];n=len(X);ix=[int(D.max(axis=1).argmax())]
 while len(ix)<min(n,12):a=D[:,ix].min(axis=1);a[ix]=-1;ix.append(int(a.argmax()))
 while time.perf_counter()-st<limit:
  rem=limit-(time.perf_counter()-st)
  if rem<.05:break
  core=np.asarray(ix,int);grid=g.Dlo[np.ix_(core,core)],g.Dhi[np.ix_(core,core)];subB=B*int(q[core].sum())/int(q.sum());m=Hetero(X[core],C,2,sigma,limit=rem,q=q[core],grids=grid,D=D[np.ix_(core,core)],total_budget=subB);assert m.cf==[caps[i]for i in core];r=m.run();lb=max(lb,r['dual']);obj,bb,rr,ww=full_upper(g,core,r);u=up(obj)
  if u<ub:ub=u;best=(obj,bb,rr,ww)
  logs.append(dict(core=list(ix),status=r['status'],lower=r['dual'],full_lower=lb,upper=r['primal'],full_upper=ub,elapsed=time.perf_counter()-st))
  if ub-lb<1e-6*max(1,ub)or len(ix)==n or r['status']=='timelimit':break
  md=(D@bb.T-np.einsum('ij,jk,ik->i',bb,D,bb)[None,:]/2-rr[None,:]).min(axis=1);score=np.maximum(0,md)*g.caps;score[ix]=-np.inf;order=np.argsort(-score,kind='stable');ix.extend([int(i)for i in order if i not in ix][:min(n-len(ix),4)])
 return dict(mode='heterocap_nested_core',primal=ub,dual=lb,gap=(ub-lb)/max(ub,1e-12),status='interval_target'if ub-lb<=1e-6*max(1,ub)else 'interval_open',elapsed=time.perf_counter()-st,centers=best[1].tolist(),radii=best[2].tolist(),upper_exact_numerator=best[0].numerator,upper_exact_denominator=best[0].denominator,beta_witnesses=best[3],q=q.tolist(),total_cap=str(B),iterations=logs,sigma=sigma)

def one(name,metric):
 f=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));X=np.load(f).T;sig=float(np.median(cdist(X,X,'sqeuclidean')))if metric=='rbf'else None;r=run(X,.1,sig,limit=12);r.update(dataset=name,n=len(X),C=.1,p=2,origin=str(f),metric=metric);return r
if __name__=='__main__':
 jobs=[(n,m)for n in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']for m in ['linear','rbf']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4)as e:
  fs={e.submit(one,*j):j for j in jobs}
  for f in concurrent.futures.as_completed(fs):
   j=fs[f]
   try:r=f.result()
   except Exception as err:r=dict(dataset=j[0],metric=j[1],error=repr(err))
   print(j,r.get('status'),r.get('gap'),r.get('error'),flush=True)
   with open('heterocap_core_results.jsonl','a')as o:o.write(json.dumps(r)+'\n')
