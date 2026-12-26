"""Outward integer-grid certificates for center-eliminated MSVDD branching.
All source floats in [-1,1] interpreted as their exact dyadic values. C decimal.
Exact integer computations form certificate bounds. Floats only select witnesses.
"""
from fractions import Fraction
import math,time
import numpy as np
from scipy.spatial.distance import cdist
from bnb import Solver
F=2**27;Q=2**30;G=2**22;L=2**24

def down(a):return math.nextafter(float(a),-math.inf)
def up(a):return math.nextafter(float(a),math.inf)
def sumdown(xs):
 s=0.
 for x in xs:s=down(s+x)
 return max(0.,s)
class Guarded(Solver):
 def __init__(self,X,C,p,limit=8,lookahead=True):
  super().__init__(X,C,p,limit,lookahead)
  assert np.isfinite(X).all() and np.max(np.abs(X))<=4 and X.shape[1]<=64
  self.cf=Fraction(str(C));self.cap=int(self.cf*Q);self.ql=np.floor(X*F).astype(np.int64);self.qu=np.ceil(X*F).astype(np.int64)
  n,d=X.shape; maxdiff=int(self.qu.max())-int(self.ql.min());assert d*maxdiff**2<2**63
  dd=np.zeros((n,n),dtype=np.int64)
  for k in range(d):
   delta=np.maximum(0,np.maximum(self.ql[:,k,None]-self.qu[None,:,k],self.ql[None,:,k]-self.qu[:,k,None]));dd+=delta*delta
  self.Dlo=dd//(F*F//G);assert int(self.Dlo.max())*Q<2**63
  self.witness={};self.upper_exact=None;self.leaf_min=math.inf
  self.eps=max(1e-7,self.D.max()*3e-7)
 def quant(self,a):
  z=np.minimum(np.floor(np.maximum(a,0.)*Q).astype(np.int64),self.cap);s=int(z.sum());assert s<=Q and np.all(z>=0);return z
 def guard_value(self,ix,z):
  mass=int(z.sum());
  if mass==0:return 0.,0
  v=self.Dlo[np.ix_(ix,ix)]@z
  twice=sum(int(a)*int(b) for a,b in zip(z,v));return max(0.,down(Fraction(twice,2*Q*mass*G))),twice//2
 def fit(self,S):
  if S in self.cache:return self.cache[S]
  if not S:return super().fit(S)
  f=super().fit(S);lo,hi,c,R,ix,a=f;z=self.quant(a);v,N=self.guard_value(ix,z)
  self.witness[tuple(ix)]=(z,N);r=(v,hi,c,R,ix,a);self.cache[S]=r;return r
 def update(self,masks):
  fits,_,_=self.state(masks);valid=[f for f in fits if len(f[4])];
  if not valid:return
  cs=np.array([f[2] for f in valid]);r=np.array([f[3] for f in valid]);ci=np.rint(cs*F).astype(np.int64);ri=[int(round(float(v)*(F*F))) for v in r]
  # fixed dyadic centers/radii; upper bound squared distances pointwise rational.
  maxdiff=max(int(self.qu.max())-int(ci.min()),int(ci.max())-int(self.ql.min()));assert self.X.shape[1]*maxdiff**2<2**63
  di=np.maximum(np.abs(self.ql[:,None,:]-ci[None,:,:]),np.abs(self.qu[:,None,:]-ci[None,:,:]));dhi=np.sum(di*di,axis=2,dtype=np.int64)
  # maximum/minimum exact integer slack at each original observation.
  rhs=[]
  for i in range(self.n):rhs.append(max(0,min(int(dhi[i,j])-ri[j] for j in range(len(ri)))))
  exact=(Fraction(sum(ri))+self.cf*sum(rhs))/(F*F);u=up(exact)
  if u<self.ub:self.ub=u;self.upper_exact=exact;self.best=(ci.astype(float)/F,np.array(ri,dtype=float)/(F*F),list(masks))
 def extension(self,fit,inds):
  lo,hi,cen,R,ss,a=fit
  if not len(ss):return np.zeros(len(inds))
  z,N=self.witness[tuple(ss)];mass=int(z.sum());
  if not mass:return np.zeros(len(inds))
  cross=z@self.Dlo[np.ix_(ss,inds)]
  newmass=min(Q,(len(ss)+1)*self.cap);base=Fraction(N,Q*mass*G);m=mass/Q;m2=newmass/Q
  if m2<=0:return np.full(len(inds),lo)
  low=max(0,newmass-mass); high=min(self.cap,newmass);res=[]
  for cross_i in cross:
   cx=float(Fraction(int(cross_i),Q*G));A=(float(base)-cx)/(m*m2);B=(-2*float(base)+cx)/m
   st=-B/(2*A)*Q if A<0 else low;bs={low,high,int(np.clip(st,low,high))};best=lo
   for b in bs:
    # T/L scales old feasible weights down; exact new mass <= Q.
    T=min(L, max(0,(newmass-b)*L//mass));mm=T*mass+b*L
    if mm==0:continue
    value=Fraction(T*T*N+T*b*L*int(cross_i),Q*L*mm*G);best=max(best,down(value))
   res.append(best)
  return np.array(res)
 def state(self,masks):
  fits=[self.fit(s) for s in masks];return fits,sumdown(f[0] for f in fits),sum(f[1] for f in fits)
 def visit(self,masks,remaining,lb):
  if time.perf_counter()>self.deadline:self.open+=1;self.tree_lb=min(self.tree_lb,lb);return
  self.nodes+=1
  if lb>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lb);return
  if remaining==0:self.update(masks);self.tree_lb=min(self.tree_lb,lb);return
  fits,lb,uc=self.state(masks)
  if lb>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lb);return
  inds=np.array([i for i in range(self.n) if remaining>>i&1],dtype=int)
  sel=[i for f in fits for i in f[4]]
  if self.lookahead:
   ex=[]
   for j,f in enumerate(fits):
    rest=sumdown(f2[0] for k,f2 in enumerate(fits) if k!=j);bounds=self.extension(f,inds);ex.append(np.nextafter(rest+bounds,-np.inf))
   if len(masks)<self.p:ex.append(np.full(len(inds),lb))
   mins=np.min(ex,axis=0);v=int(mins.argmax());lower=max(lb,float(mins[v]));
   if lower>=self.ub-self.eps:self.tree_lb=min(self.tree_lb,lower);return
   if mins[v]-lb<self.eps:v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax()) if sel else 0
  else:v=int(self.D[np.ix_(inds,sel)].min(axis=1).argmax()) if sel else 0
  i=int(inds[v]);rest=remaining^(1<<i);children=[]
  for j in range(len(masks)+(len(masks)<self.p)):
   nm=list(masks)
   if j==len(masks):nm.append(1<<i);bound=lb
   else:
    nm[j]|=1<<i;bound=sumdown([f[0] for k,f in enumerate(fits) if k!=j]+[self.fit(nm[j])[0]])
   children.append((bound,nm))
  for bound,nm in sorted(children,key=lambda t:t[0]):self.visit(nm,rest,bound)
 def run(self):
  r=super().run();r['mode']='guarded_witness' if self.lookahead else 'guarded_plain';r['status']='interval_complete' if not self.open else 'timelimit';r['upper_exact_numerator']=self.upper_exact.numerator;r['upper_exact_denominator']=self.upper_exact.denominator;r['open']=self.open;r['grid']=[F,Q,G,L];return r
if __name__=='__main__':
 from pathlib import Path
 import sys,json
 n=int(sys.argv[1]) if len(sys.argv)>1 else 18
 with open(f'guarded{n}.jsonl','w') as out:
  for name in ['iris','wine','seeds','glass','heart','ionosphere','BCWO','segment']:
   xfile=next(Path('author_source/RDB/Data_'+name).glob('data_train_*_0.05_1.npy'));x=np.load(xfile).T[:n]
   for C in ([.15,.4] if n==18 else [.1]):
    for mode in [True]:
     sol=Guarded(x,C,2,limit=15,lookahead=mode);r=sol.run();r.update(dataset=name,C=C,p=2,n=len(x),origin=str(xfile));out.write(json.dumps(r)+'\n');out.flush();print(name,C,r['mode'],r['status'],r['primal'],r['dual'],r['elapsed'],r['nodes'],flush=True)
