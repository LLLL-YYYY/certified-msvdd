#include <stdint.h>
#include <limits.h>
extern "C" int mass_rows(const int64_t *cross,const int64_t *pref,int64_t n,int64_t b,int64_t mass,int64_t *out){
 if(n<0||b<0||mass<=0)return 1;
 const __int128 G=(1LL<<22);const __int128 den=(__int128)2*mass*G;
 for(int64_t i=0;i<n;++i){if(cross[i]<0||pref[i]<0)return 2;
  // H=Q=2^30, cancel this positive common factor exactly.
  const __int128 val=(__int128)b*((__int128)2*cross[i]+(__int128)b*pref[i])/den;
  if(val>INT64_MAX)return 3;out[i]=(int64_t)val;
 }return 0;
}
