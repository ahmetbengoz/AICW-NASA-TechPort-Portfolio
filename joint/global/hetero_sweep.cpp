#include <cmath>
#include <queue>
#include <vector>
#include <algorithm>
using namespace std;
// Two deterministic paths, not an exact heterogeneous frontier.
// Homogeneous unit-price mode includes the old exact per-list path.
extern "C" void hetero(int H,int J,int*n,double*coef,double*e,double*bias,double*A,double*q,double*pr,double*f,double eps,double*out,int*alloc){
 double Q=0,L=log(20.);for(int h=0;h<H;h++)Q+=q[h]*n[h];
 for(int j=0;j<J;j++){
  double *u=out+j*6,*c=coef+j*H;int *o=alloc+j*3*H;double slack=eps-e[j];if(slack<0||A[j]>=Q)continue;
  for(int path=0;path<2;path++){
   vector<int> m(H);priority_queue<pair<double,int>> pq;double K=0,P=0;long double V=0;
   auto weight=[&](int h){return path==0?1.:max(1e-12,q[h]+pr[h]);};
   for(int h=0;h<H;h++)if(c[h]>0){m[h]=1;K+=q[h];P+=pr[h]+f[h];if(n[h]>1){V+=c[h]*(1.-1./n[h]);pq.emplace(c[h]/(2*weight(h)),-h);}}
   while(Q-A[j]-K-P>0){
    double D=Q-A[j]-K,v=pq.empty()?0.:max(0.,(double)V),r=sqrt(L*v),ub=D-P;
    bool useful=false;
    for(int z=0;z<3;z++){
     double g=slack-(z==2?bias[j]:0);
     if(g<0||ub<=u[z])continue;useful=true;
     double p=z==0?double(r<=.5*g):(v==0?1.:(g>r?-expm1(-(g-r)*(g-r)/v):0.));
     double score=p*D-P;
     if(score>u[z]){u[z]=score;u[3+z]=p;copy(m.begin(),m.end(),o+z*H);}
    }
    if(pq.empty()||!useful)break;
    auto [d,neg]=pq.top();pq.pop();int h=-neg;int old=m[h]++;V-=c[h]/(double(old)*(old+1));K+=q[h];P+=pr[h];
    if(m[h]<n[h])pq.emplace(c[h]/(double(m[h])*(m[h]+1)*weight(h)),-h);
   }
  }
 }
}
