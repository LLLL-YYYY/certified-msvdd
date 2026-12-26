#include <stdint.h>
#include <queue>
#include <vector>
#include <algorithm>
#include <limits.h>
// Inputs within checked signed range. Integer min assignment via exchange sorting.
extern "C" int cap3(const int64_t*a,const int64_t*b,const int64_t*c,int n,int na,int nb,int64_t*out){
 if(n<0||na<0||nb<0||na+nb>n)return 1;
 std::vector<int> ix(n);for(int i=0;i<n;i++)ix[i]=i;
 std::sort(ix.begin(),ix.end(),[&](int i,int j){__int128 x=(__int128)a[i]-b[i],y=(__int128)a[j]-b[j];return x==y?i<j:x<y;});
 const __int128 INF=(__int128)1<<110;std::vector<__int128>L(n+1,INF),R(n+1,INF);if(na==0)std::fill(L.begin(),L.end(),0);if(nb==0)std::fill(R.begin(),R.end(),0);
 std::priority_queue<__int128>q;__int128 sum=0;
 if(na)for(int k=0;k<n;k++){auto v=(__int128)a[ix[k]]-c[ix[k]];q.push(v);sum+=v;if((int)q.size()>na){sum-=q.top();q.pop();}if((int)q.size()==na)L[k+1]=sum;}
 while(!q.empty())q.pop();sum=0;
 if(nb)for(int k=n-1;k>=0;k--){auto v=(__int128)b[ix[k]]-c[ix[k]];q.push(v);sum+=v;if((int)q.size()>nb){sum-=q.top();q.pop();}if((int)q.size()==nb)R[k]=sum;}
 __int128 best=INF,base=0;for(int i=0;i<n;i++)base+=c[i];for(int t=na;t<=n-nb;t++)best=std::min(best,L[t]+R[t]);best+=base;if(best>INT64_MAX||best<INT64_MIN)return 2;*out=(int64_t)best;return 0;
}
