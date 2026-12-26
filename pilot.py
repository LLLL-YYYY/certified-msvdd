"""Pilot: distance-witness lifted cuts for published primal MSVDD.
Uses author's immutable preprocessed matrices. No test labels enter optimization.
"""
import os,time,json,itertools,glob,sys,math
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from pyscipopt import Model,quicksum

def witness(D,C):
    s=len(D); m=min(1.,s*C)
    if s<2: return np.full(s,m/s if s else 0),0.,np.zeros(s)
    a=np.full(s,m/s)
    if m<s*C-1e-10:
        r=minimize(lambda a: -a@D@a/(2*m),a,jac=lambda a:-D@a/m,method='SLSQP',bounds=[(0,C)]*s,constraints=[{'type':'eq','fun':lambda a:a.sum()-m,'jac':lambda a:np.ones(s)}],options={'maxiter':160,'ftol':1e-12})
        if np.isfinite(r.x).all(): a=np.clip(r.x,0,C); a=a*min(1,m/a.sum()); m=a.sum()
    if m<=0:return a,0.,np.zeros(s)
    w=(a[:,None]*a[None,:])*D/m
    b=w.sum(axis=1); v=b.sum()/2
    return a,v,b

def supports(X,C,p):
    D=cdist(X,X,'sqeuclidean'); n=len(X); pairs=[]
    for i,j in itertools.combinations(range(n),2):
        pairs.append((i,j))
    # Data-only supports: all pairs + deterministic local/global witness groups.
    sets=set(pairs)
    for k in {min(n, max(3,int(np.ceil(1/C)))), min(n,max(4,2*int(np.ceil(1/C))))}:
      for i in range(n):
        idx=np.argsort(D[i],kind='stable')
        sets.add(tuple(sorted(idx[:k]))); sets.add(tuple(sorted(np.r_[i,idx[-(k-1):]])))
    sets.add(tuple(range(n)))
    lab=KMeans(n_clusters=p,n_init=5,random_state=0).fit_predict(X)
    for j in range(p):
        idx=np.flatnonzero(lab==j)
        if len(idx)>1:sets.add(tuple(idx))
    out=[]
    for s in sorted(sets,key=lambda x:(len(x),x)):
      ind=np.array(s); a,V,b=witness(D[np.ix_(ind,ind)],C); keep=a>1e-12
      if V>1e-11: out.append((ind[keep],a[keep],V,b[keep]))
    return out

def solve(X,C,p,mode,limit=8.):
    t0=time.perf_counter(); n,d=X.shape; D=cdist(X,X,'sqeuclidean'); M=float(D.max())
    m=Model('MSVDD'); m.hideOutput(); m.setRealParam('limits/time',limit); m.setIntParam('parallel/maxnthreads',1); m.setIntParam('randomization/randomseedshift',0); m.setRealParam('numerics/feastol',1e-7); m.setRealParam('limits/gap',1e-5)
    c=[[m.addVar(lb=float(X[:,k].min()),ub=float(X[:,k].max()),name=f'c_{j}_{k}') for k in range(d)] for j in range(p)]
    R=[m.addVar(lb=0,ub=M,name=f'R{j}') for j in range(p)]
    xi=[m.addVar(lb=0,ub=M,name=f'x{i}') for i in range(n)]
    z=[[m.addVar(vtype='B',name=f'z{i}_{j}') for j in range(p)] for i in range(n)]
    for i in range(n):
      m.addCons(quicksum(z[i])==1)
      for j in range(p):
        m.addCons(quicksum((float(X[i,k])-c[j][k])**2 for k in range(d))<=R[j]+xi[i]+float(D[i].max())*(1-z[i][j]))
    for j in range(p-1): m.addCons(R[j]<=R[j+1])
    m.setObjective(quicksum(R)+C*quicksum(xi),'minimize')
    ncuts=0
    if mode=='lift':
      for ix,a,V,b in supports(X,C,p):
        mass=float(a.sum())
        for j in range(p):
          m.addCons(mass*R[j]+quicksum(float(ai)*xi[i] for ai,i in zip(a,ix))>=float(V)-quicksum(float(bi)*(1-z[i][j]) for bi,i in zip(b,ix)))
          ncuts+=1
    # same data-only feasible warm start: single sphere center all equal, exact slack.
    # Avoid asymmetric heuristic assistance; SCIP public defaults otherwise identical.
    build=time.perf_counter()-t0; m.optimize(); rt=time.perf_counter()-t0
    ret=dict(mode=mode,n=n,d=d,C=C,p=p,cuts=ncuts,status=str(m.getStatus()),elapsed=rt,build=build,solvetime=m.getSolvingTime(),dual=m.getDualbound(),nodes=m.getNNodes(),gap=m.getGap(),primal=m.getPrimalbound())
    if m.getNSols()>0:
      centers=np.array([[m.getVal(c[j][k]) for k in range(d)]for j in range(p)]); radii=np.array([m.getVal(v) for v in R]); ret['centers']=centers.tolist();ret['radii']=radii.tolist()
      err=np.maximum(0,(cdist(X,centers,'sqeuclidean')-radii).min(axis=1));ret['replayed_objective']=float(radii.sum()+C*err.sum())
    return ret

def main():
    # Deterministic first 18 observations, an initial computational pilot only, no test tuning.
    from pathlib import Path
    out=Path('pilot_results.jsonl'); out.write_text('')
    for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
      xfile=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy')); x=np.load(xfile).T[:18]
      for C in [0.15,0.4]:
        for mode in ['base','lift']:
          r=solve(x,C,2,mode,limit=5); r.update(dataset=name,origin=str(xfile),subset='first18',seed=1)
          with out.open('a') as f:f.write(json.dumps(r)+'\n')
          print(name,C,mode,r['status'],round(r['primal'],6),round(r['dual'],6),round(r['elapsed'],3),r['nodes'],flush=True)
if __name__=='__main__':main()
