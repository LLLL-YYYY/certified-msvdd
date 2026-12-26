"""Exact integer native row evaluation and prefix cache. Python fallback follows
same formula; 128-bit multiplication used only after validating operands."""
import ctypes,functools
from pathlib import Path
import numpy as np
from guarded import Q,G
from occupancy_lower import H
from conditional_mass import prepare
p=Path(__file__).with_name('mass_rows.so');lib=ctypes.CDLL(str(p))if p.exists()else None
if lib:
 f=lib.mass_rows;P=ctypes.POINTER(ctypes.c_int64);f.argtypes=[P,P,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,P];f.restype=ctypes.c_int

def rows(cross,pref,b,m):
 cross=np.ascontiguousarray(cross,dtype=np.int64);pref=np.ascontiguousarray(pref,dtype=np.int64)
 assert len(cross)==len(pref)and b>=0 and m>0
 if not lib:return np.array([int(b)*(2*int(x)+int(b)*int(y))//(2*int(m)*G)for x,y in zip(cross,pref)],np.int64)
 out=np.empty_like(cross);P=ctypes.POINTER(ctypes.c_int64);rc=f(cross.ctypes.data_as(P),pref.ctypes.data_as(P),len(out),b,m,out.ctypes.data_as(P));assert rc==0,rc;return out

def fast_options(prep,P,r,cap):
 ret={}
 for m,pair,cross in prep:
  b=0 if r==0 else min(cap,(Q-m)//r);mass=m+r*b
  if mass==0:c=0;a=np.zeros(len(cross),np.int64)
  else:
   c=pair//(mass*G)
   a=np.zeros(len(cross),np.int64)if r==0 else rows(cross,P[:,r],b,mass)
  ret[(c,a.tobytes())]=(c,a)
 return list(ret.values())

if __name__=='__main__':
 import random
 rng=random.Random(20261229);count=0
 for j in range(1000):
  m=rng.randrange(1,Q+1);b=rng.randrange(0,m+1);x=np.array([rng.randrange(0,1<<54)for _ in range(30)],np.int64);y=np.array([rng.randrange(0,1<<34)for _ in range(30)],np.int64)
  a=rows(x,y,b,m);z=[b*(2*int(u)+b*int(v))//(2*m*G)for u,v in zip(x,y)];assert a.tolist()==z;count+=len(a)
 print('PASS exact cpp integer rows',count)
