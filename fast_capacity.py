import ctypes
import numpy as np
from pathlib import Path
from ternary_capacity import capacity as pycap
p=Path(__file__).with_name('capacity_native.so');lib=ctypes.CDLL(str(p))if p.exists()else None
if lib:
 f=lib.cap3;P=ctypes.POINTER(ctypes.c_int64);f.argtypes=[P,P,P,ctypes.c_int,ctypes.c_int,ctypes.c_int,P];f.restype=ctypes.c_int

def capacity(costs,sizes):
 if len(costs)!=3 or not lib:return pycap(costs,sizes)
 a,b,c=[np.ascontiguousarray(v,dtype=np.int64)for v in costs];n=len(a);assert len(b)==n and len(c)==n and sum(sizes)==n;P=ctypes.POINTER(ctypes.c_int64);out=ctypes.c_int64();rc=f(a.ctypes.data_as(P),b.ctypes.data_as(P),c.ctypes.data_as(P),n,sizes[0],sizes[1],ctypes.byref(out));assert rc==0;return out.value
if __name__=='__main__':
 rng=np.random.default_rng(41)
 for i in range(2000):
  n=int(rng.integers(1,150));sizes=tuple(int(x)for x in rng.multinomial(n,[.2,.3,.5]));c=rng.integers(-100000000000,100000000000,size=(3,n),dtype=np.int64);assert capacity(c,sizes)==pycap(c,sizes)
 print('PASS 2000 exact ternary native comparisons')
