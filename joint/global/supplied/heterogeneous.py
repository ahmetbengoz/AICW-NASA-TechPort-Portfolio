"""Exact class-reduced portfolio and Pareto sample solver; independent direct oracle."""
import itertools as it, math, csv, time
from pathlib import Path
import global_check as gc
TOL=1e-9; MODES=('fixed','scenario','calibrated')

def score(mode,g,V,D,P):
    if D<=0:return 0.
    r=math.sqrt(gc.LOG*max(V,0))
    if mode=='fixed':return max(0.,D-P) if g>=-TOL and r<=.5*max(g,0)+TOL else 0.
    p=float(g>=-TOL) if V<=1e-15 else (-math.expm1(-(g-r)**2/V) if g>r else 0.)
    return max(0.,p*D-P)

def cost_terms(d,pr,m):
    c,q,a,f=pr
    return sum(ch*qh*(n-s) for ch,qh,n,s in zip(c,q,d['n'],m)),sum(ch*(ah-1)*s+fh*bool(s) for ch,ah,fh,s in zip(c,a,f,m))

def frontier(w,n,pr):
    c,q,a,f=pr; states=[(0.,0.,0.,())]
    for h,(wh,nh) in enumerate(zip(w,n)):
        ah=wh*wh*(.5+1/nh)
        opts=[(c[h]*q[h]*m,c[h]*(a[h]-1)*m+f[h]*bool(m),ah*(1/m-1/nh) if m else 0.,m) for m in (range(1,nh+1) if wh else (0,))]
        labels={}
        for K,P,V,vec in states:
            for k,p,v,m in opts:
                key=(K+k,P+p); val=(V+v,vec+(m,))
                if key not in labels or val[0]<labels[key][0]:labels[key]=val
        ordered=sorted((k,p,v,vec) for (k,p),(v,vec) in labels.items())
        pp=sorted(set(x[1] for x in ordered)); ix={p:i+1 for i,p in enumerate(pp)}; tree=[math.inf]*(len(pp)+1); states=[]
        for K,P,V,vec in ordered:
            j=ix[P]; k=j; best=math.inf
            while k:best=min(best,tree[k]);k-=k&-k
            if best<=V:continue
            states.append((K,P,V,vec));k=j
            while k<len(tree):tree[k]=min(tree[k],V);k+=k&-k
    return states

def evaluate(X,d,pr):
    t,r,e,w,b=gc.metrics(X,d,d['score']);A=d['ct']*t+d['cf']*r
    if t>d['B']:return [(0,None)]*3,0
    Q=sum(c*q*n for c,q,n in zip(pr[0],pr[1],d['n']));ans=[(0.,None) for _ in MODES];labels=frontier(w,d['n'],pr)
    for K,P,V,m in labels:
        for i,mode in enumerate(MODES):
            z=score(mode,d['eps']-e-(b if i==2 else 0),V,Q-K-A,P)
            if z>ans[i][0]+TOL:ans[i]=(z,(X,m))
    return ans,len(labels)

def solve(d,pr,menu=None):
    best=[(0.,None) for _ in MODES];leaves=labels=0;k=len(d['R']);Q=sum(c*q*n for c,q,n in zip(pr[0],pr[1],d['n']))
    def check(X):
        nonlocal leaves,labels
        a,l=evaluate(X,d,pr);leaves+=1;labels+=l
        for j,z in enumerate(a):
            if z[0]>best[j][0]+TOL:best[j]=z
    if menu is not None:
        for X in menu:check(X)
    else:
        ps=gc.profiles(d,d['score']);suffix=[0]*(len(ps)+1)
        for h in range(len(ps)-1,-1,-1):suffix[h]=suffix[h+1]+len(d['groups'][h])
        def dfs(h,X,x,t,A,C):
            if x>k or x+suffix[h]<k or t>d['B'] or Q-A-C<=min(z[0] for z in best)+TOL:return
            if h==len(ps):check(X);return
            for Y,y,u,a,active in ps[h]:
                charge=(pr[0][h]*pr[1][h]+pr[0][h]*(pr[2][h]-1)+pr[3][h])*active
                dfs(h+1,X|Y,x+y,t+u,A+a,C+charge)
        dfs(0,frozenset(),0,0,0.,0.)
    return best,leaves,labels

def oracle(d,pr):
    n=d['n'];R=d['R'];X0=d['X0'];k=len(R);ans=[0.]*3
    for tup in it.combinations(d['score'],k):
        X=set(tup);transfer=0;widths=[];bias=0.
        for h,I in enumerate(map(set,d['groups'])):
            transfer+=max(0,len(X&I)-len(X0&I));u=len((R-X)&I);v=len((X-R)&I)
            widths.append((min(d['L'][h],u)+min(d['L'][h],v))*n[h]/(k*d['T'][h]));bias+=(u+v)*d['beta'][h]/k
        if transfer>d['B']:continue
        A=d['ct']*transfer+d['cf']*len(X-X0);e=(sum(d['score'][i] for i in R)-sum(d['score'][i] for i in X))/k
        for m in it.product(*(range(1,nh+1) if w else (0,) for w,nh in zip(widths,n))):
            V=sum(w*w*(.5+1/nh)*(1/s-1/nh) for w,nh,s in zip(widths,n,m) if w)
            D=sum(ch*qh*(nh-s) for ch,qh,nh,s in zip(pr[0],pr[1],n,m))-A
            P=sum(ch*(ah-1)*s+fh*(s>0) for ch,ah,fh,s in zip(pr[0],pr[2],pr[3],m))
            if D<=0:continue
            g=d['eps']-e;radius=math.sqrt(math.log(20)*V)
            if g>=-TOL and radius<=.5*max(g,0)+TOL:ans[0]=max(ans[0],D-P)
            for j,g in enumerate((g,g-bias),1):
                p=float(g>=-TOL) if V<=1e-15 else (1-math.exp(-(g-radius)**2/V) if g>radius else 0.)
                ans[j]=max(ans[j],p*D-P)
    return ans

def prices(d,case):
    H=len(d['n']);c=[1.,1.25,.75];q=[.75,.5,1.];a=[1.,48/31,61/31];f=[0.,.5,1.]
    if case=='homogeneous':return ([1.]*H,[1.]*H,[1.]*H,[0.]*H)
    if case=='mixed':return tuple([v[h%3] for h in range(H)] for v in (c,q,a,f))
    if case=='setup':return ([1.]*H,[1.]*H,[1.,1.304,1.536][:H],[2. if h%2 else .5 for h in range(H)])
    if case=='zero':return ([1.]*H,[0.]*H,[1.]*H,[0.]*H)
    raise ValueError(case)

def main():
    rows=[];st=time.perf_counter()
    for seed in range(65100,65180):
        H=2 if seed%4 else 3;d=gc.instance(seed,H=H,P=4 if H==2 else 3,nrange=(4,7),pilot=300)
        if seed>=65140:
            d['B']=0
            k=len(d['R']); all_i=sum(d['groups'],[])
            left=frozenset(all_i[:k]);right=frozenset(all_i[-k:]);d['X0']=max([left,right],key=lambda X:sum(max(0,len(d['R']&set(I))-len(X&set(I))) for I in d['groups']))
            assert gc.metrics(d['R'],d,d['score'])[0]>0
        d['eps']=.20;d['ct']=.5;d['cf']=.5
        for case in ('homogeneous','mixed','setup','zero'):
            pr=prices(d,case);ans,l,n=solve(d,pr);ref=oracle(d,pr);men,_,_=solve(d,pr,gc.menu(d));F,Y=gc.complete(d)
            for j,mode in enumerate(MODES):
                z,plan=ans[j];assert abs(z-ref[j])<1e-8,(seed,case,mode,z,ref[j]);assert z>=men[j][0]-TOL
                success=error=False;realised=0.;reads=0;nonidentity=False
                if plan:
                    _,success,error=gc.run_plan(ans[j],d,F);X,m=plan;t,r,*_=gc.metrics(X,d,d['score']);A=d['ct']*t+d['cf']*r;Q,P=cost_terms(d,pr,m);realised=(Q-A+F-sum(d['n']) if success else 0)-P;reads=sum(m);nonidentity=X!=d['R']
                rows.append(dict(seed=seed,H=H,restricted=seed>=65140,case=case,mode=mode,score=z,oracle=ref[j],menu=men[j][0],leaves=l,labels=n,attempt=bool(plan),nonidentity=nonidentity,early=success,false=error,reads=reads,realised=realised))
    p=Path(__file__).with_name('hetero_synthetic.csv')
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('comparisons',len(rows),'max abs error',max(abs(x['score']-x['oracle']) for x in rows),'elapsed',time.perf_counter()-st)
    for case in ('homogeneous','mixed','setup','zero'):
        for mode in MODES:
            rr=[r for r in rows if r['case']==case and r['mode']==mode];print(case,mode,'attempt',sum(r['attempt'] for r in rr),'nonidentity',sum(r['nonidentity'] for r in rr),'gain',sum(r['score']>r['menu']+TOL for r in rr),'early',sum(r['early'] for r in rr),'false',sum(r['false'] for r in rr))
if __name__=='__main__':main()
