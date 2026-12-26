"""Exploratory validation-only selection for deletion-stable geometric scoring.
Rep 1 (.05) is development, not held-out. No claim of novelty for standard scaling.
"""
from pathlib import Path
import numpy as np,json,time
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score,average_precision_score
from bnb import Solver

def outputs(X,Q,centers,radii,C):
 D=cdist(Q,centers,'sqeuclidean'); base=D-radii;assign=(cdist(X,centers,'sqeuclidean')-radii).argmin(axis=1);solver=Solver(X,C,len(centers));components=[];spread=[];normalized=[]
 global_scale=max(np.median(np.maximum(radii,1e-9)),np.median(cdist(X,X,'sqeuclidean'))*.05,1e-8)
 for j in range(len(centers)):
  ix=np.flatnonzero(assign==j);S=sum(1<<int(i) for i in ix)
  if len(ix)<2:components.append(base[:,j]+global_scale);spread.append(np.zeros(len(Q)));normalized.append((base[:,j]+global_scale)/global_scale);continue
  f=solver.fit(S);a=f[5];supports=ix[a>1e-8];rep=[base[:,j]]
  for i in supports:
   _,_,c,R,_,_=solver.fit(S^(1<<int(i)));rep.append(np.sum((Q-c)**2,axis=1)-R)
  R=np.asarray(rep);med=np.median(R,axis=0);hi=np.quantile(R,.8,axis=0);components.append(med);spread.append(hi-med);normalized.append(hi/max(radii[j],global_scale*.25))
 A=np.stack(components,axis=1);B=np.stack(spread,axis=1);N=np.stack(normalized,axis=1)
 return {'raw':base.min(axis=1),'relative':(base/np.maximum(radii,global_scale*.25)).min(axis=1),'jackknife_median':A.min(axis=1),'jackknife_upper':(A+B).min(axis=1),'jackknife_relative':N.min(axis=1)}
if __name__=='__main__':
 results=[]
 for line in open('guarded1000.jsonl'):
  r=json.loads(line);f=Path(r['origin']);d=f.parent;X=np.load(f).T;v=next(d.glob('data_val_*_0.05_1.npy'));t=next(d.glob('data_test_*_0.05_1.npy'));V=np.load(v).T;T=np.load(t).T;yv=np.load(str(v).replace('data_val','clust_val'))==-1;yt=np.load(str(t).replace('data_test','clust_test'))==-1
  scores=outputs(X,np.vstack([V,T]),np.array(r['centers']),np.array(r['radii']),r['C']);dic={k:{'val':float(roc_auc_score(yv,s[:len(V)])),'test':float(roc_auc_score(yt,s[len(V):])),'test_ap':float(average_precision_score(yt,s[len(V):]))} for k,s in scores.items()};best=max(dic,key=lambda k:dic[k]['val']);results.append(dict(dataset=r['dataset'],score=dic,selected=best));print(r['dataset'],best,dic,flush=True)
 open('score_pilot.json','w').write(json.dumps(results,indent=2))
