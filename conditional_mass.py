"""Cardinality-aware nonuniform dual mass extension.
For a partial group I, retain a scaled feasible dual witness w_i, append the same
mass b on each of r future members. Compute old-old, old-new, and optimistic
new-new row sums with the exact total mass M. Max over mass allocations, min
over exact occupancy profiles and capacity-respecting assignments. This is a
joint multi-point extension, not a sum of incompatible one-point witnesses.
"""
import numpy as np,math,time,json,itertools
from fractions import Fraction as Fr
from guarded import G,Q,down
from occupancy_lower import H,binary

def prepare(D,ids,U,w):
 opts=[];ids=np.asarray(ids,dtype=int);w=np.asarray(w,dtype=np.int64)
 # include exact full witness, 3 retained scales and zero; mass cap enforced.
 for t in [0,1,2,3,4]:
  u=w*t//4;m=int(u.sum());pair=sum(int(a)*int(b)for a,b in zip(u,D[np.ix_(ids,ids)]@u))//2 if len(ids)else 0;cross=D[np.ix_(U,ids)]@u if len(ids)else np.zeros(len(U),np.int64);opts.append((m,pair,[int(x)for x in cross]))
 return opts

def cost_options(prep,P,r,cap):
 # P columns prefix over all U distances incl zero diagonal; r>=0.
 out=[]
 for m,pair,cross in prep:
  b=0 if r==0 else min(cap,(Q-m)//r);M=m+r*b
  if M==0:
   out.append((0,np.zeros(len(cross),np.int64)));continue
  den=2*Q*M*G;const=(2*pair*H)//den
  if r==0:row=np.zeros(len(cross),np.int64)
  else:row=np.array([((2*b*x+b*b*int(y))*H)//den for x,y in zip(cross,P[:,r])],dtype=np.int64)
  out.append((const,row))
 return out

def conditional_mass(D,masks,n,kmin,C,dual_weights):
 # p=2 exact cardinality, while missing assigned cluster may be empty partial.
 I=[np.array([i for i in range(n)if s>>i&1],int)for s in masks];ws=list(dual_weights)
 if len(I)==1:I.append(np.zeros(0,int));ws.append(np.zeros(0,np.int64))
 a,b=map(len,I);U=np.setdiff1d(np.arange(n),np.r_[I[0],I[1]],assume_unique=True);r=len(U);cap=int(Fr(str(C))*Q)
 if max(a,kmin)+max(b,kmin)>n:return float('inf')
 P=np.column_stack([np.zeros(r,np.int64),np.cumsum(np.sort(D[np.ix_(U,U)],axis=1),axis=1,dtype=np.int64)]);prep=[prepare(D,i,U,w)for i,w in zip(I,ws)];best=None
 for s in range(max(a,kmin),n-max(b,kmin)+1):
  r1=s-a;r2=n-s-b;v=0
  if not (0<=r1<=r and 0<=r2<=r):continue
  o1=cost_options(prep[0],P,r1,cap);o2=cost_options(prep[1],P,r2,cap)
  # valid max across fixed witness choices, not mixing the choices pointwise.
  for c1,x in o1:
   for c2,y in o2:v=max(v,c1+c2+binary(x,y,r1))
  best=v if best is None else min(best,v)
 return float('inf')if best is None else max(0,down(Fr(best,H)))

if __name__=='__main__':
 # Independent oracle is separate; this file is an implementation only.
 pass
