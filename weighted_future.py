"""Nonuniform future dual mass. A selected future group has unknown membership,
so choose fixed weights whose largest-r sum is below remaining capacity. Using
upper mass denominator preserves bound for every membership. Weighted nearest
row prefix retains pair couplings with assigned points and remaining cardinality.
"""
import numpy as np
from guarded import G,Q
from occupancy_lower import H

def extra_options(D,ids,U,w,r,cap):
 if r==0 or len(U)==0:return []
 ids=np.asarray(ids,int);U=np.asarray(U,int);w=np.asarray(w,np.int64);DU=D[np.ix_(U,U)];out=[]
 for sc in [2,3,4]:
  u=w*sc//4;m=int(u.sum());budget=Q-m
  if budget<=0:continue
  cross=D[np.ix_(U,ids)]@u if len(ids)else DU.sum(axis=1,dtype=np.int64);avg=max(1,int(sum(int(a)for a in cross)//len(U)))
  # Two fixed integer weight shapes: emphasized cross-distance and softened contrast.
  raw=np.asarray([1+min(24,8*int(v)//avg)for v in cross],np.int64)
  denom=int(np.partition(raw,len(raw)-r)[-r:].sum());v=np.array([min(cap,(budget*int(z))//denom)for z in raw],np.int64);vm=int(np.partition(v,len(v)-r)[-r:].sum());assert vm<=budget and np.all(v<=cap);M=m+vm
  if M==0:continue
  # If no assigned points, cross must be zero (ranking used row distance only).
  if not len(ids):cross=np.zeros(len(U),np.int64)
  old=sum(int(x)*int(y)for x,y in zip(u,D[np.ix_(ids,ids)]@u))//2 if len(ids)else 0
  weighted=DU*v[None,:];assert int(weighted.max())*r<2**63
  pref=np.sort(weighted,axis=1)[:,:r].sum(axis=1,dtype=np.int64);d=2*Q*M*G;const=(2*old*H)//d
  row=np.array([((2*int(b)*int(a)+int(b)*int(p))*H)//d for b,a,p in zip(v,cross,pref)],np.int64);out.append((const,row))
 return out
