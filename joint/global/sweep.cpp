#include <cmath>
#include <queue>
#include <vector>
#include <algorithm>
using namespace std;
extern "C" void sweep(int H,int J,int *n,double *coef,double *e,double *bias,double *A,double price,double eps,double *out,int *alloc){
 double L=log(20.),N=0;for(int h=0;h<H;h++)N+=n[h];
 for(int j=0;j<J;j++){
  double *u=out+j*6,*c=coef+j*H;
  int *o=alloc+j*3*H;
  double slack=eps-e[j];
  if(slack<0||A[j]>=N)continue;
  vector<int> m(H);priority_queue<pair<double,int>> q;int M=0;long double v=0;
  for(int h=0;h<H;h++)if(c[h]>0){m[h]=1;M++;if(n[h]>1){v+=c[h]*(1.-1./n[h]);q.emplace(c[h]/2,-h);}}
  while(A[j]+price*M<N){
   double V=q.empty()?0.:max(0.,(double)v),r=sqrt(L*V),D=N-A[j]-M,upper=D-(price-1)*M;
   for(int z=0;z<3;z++){
    if(upper<=u[z])continue;
    double g=slack-(z==2?bias[j]:0);
    if(g<0)continue;
    double p=z==0?double(r<=.5*g):(V==0?1.:(g>r?-expm1(-(g-r)*(g-r)/V):0.));
    double sc=p*D-(price-1)*M;
    if(sc>u[z]){u[z]=sc;u[3+z]=p;copy(m.begin(),m.end(),o+z*H);}
   }
   if(q.empty()||((upper-price<=u[0])&&(upper-price<=u[1])&&(slack<bias[j]||upper-price<=u[2])))break;
   auto [v0,neg]=q.top();q.pop();int h=-neg;v-=v0;int b=++m[h];++M;
   if(b<n[h])q.emplace(c[h]/(double(b)*(b+1)),-h);
  }
 }
}
