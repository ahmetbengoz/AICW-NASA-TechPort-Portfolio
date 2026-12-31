"""Exact class-reduced planning, with independent exhaustive validation.
Python 3.11+, standard library only. Run: python global_check.py
Synthetic numerical verification, not Pabulib replays.
"""
import itertools as it, math, random, heapq, csv, time, statistics as st
from pathlib import Path
ALPHA=.05; RHO=.5; LOG=math.log(1/ALPHA); TOL=1e-10

def metrics(X,d,score):
    R,X0=d['R'],d['X0']; k=len(R); e=(sum(score[i] for i in R)-sum(score[i] for i in X))/k
    t=r=0; w=[]; b=0
    for h,I in enumerate(d['groups']):
        I=set(I); q=len(X0&I); x=len(X&I); t+=max(x-q,0); r+=len((X-X0)&I)
        minus=len((R-X)&I); plus=len((X-R)&I)
        w.append(d['n'][h]/d['T'][h]/k*(min(d['L'][h],minus)+min(d['L'][h],plus)))
        b+=d['beta'][h]*(minus+plus)/k
    return t,r,e,w,b

def vfun(w,n,m):
    return sum(x*x*(1+2/y)/2*(1/z-1/y) for x,y,z in zip(w,n,m) if x>0)

def prefixes(w,n):
    m=[int(x>0) for x in w]; a=[x*x*(1+2/y)/2 for x,y in zip(w,n)]; heap=[]
    for h in range(len(n)):
        if m[h] and m[h]<n[h]: heapq.heappush(heap,(-a[h]/(m[h]*(m[h]+1)),h))
    yield tuple(m),vfun(w,n,m)
    while heap:
        _,h=heapq.heappop(heap); m[h]+=1
        if m[h]<n[h]: heapq.heappush(heap,(-a[h]/(m[h]*(m[h]+1)),h))
        yield tuple(m),vfun(w,n,m)

def value(mode,A,M,V,e,b,d):
    N=sum(d['n']); a=d['a']; eps=d['eps']; s=eps-e
    if mode=='fixed':
        if s < -TOL or math.sqrt(LOG*max(V,0))>RHO*max(s,0)+TOL: return -math.inf
        return N-A-a*M if A+a*M<N-TOL else -math.inf
    b=b if mode=='calibrated' else 0
    g=s-b; D=N-M-A
    if D<=0: return -math.inf
    if V<=1e-15: p=float(g>=-TOL)
    else:
        u=g-math.sqrt(LOG*V); p=-math.expm1(-u*u/V) if u>0 else 0
    return p*D-(a-1)*M

def evaluate(X,d,mode,oracle=False):
    t,r,e,w,b=metrics(X,d,d['score']); A=d['ct']*t+d['cf']*r
    if t>d['B']: return (0,None)
    n=d['n']; best=(0,None)
    alloc=((m,vfun(w,n,m)) for m in it.product(*(range(1,y+1) if x>0 else [0] for x,y in zip(w,n)))) if oracle else prefixes(w,n)
    for m,V in alloc:
        M=sum(m)
        if not oracle and A+d['a']*M>=sum(n)-TOL: break # score <= N-A-aM
        val=value(mode,A,M,V,e,b,d)
        if val>best[0]+TOL: best=(val,(frozenset(X),tuple(m)))
        if not oracle and mode=='fixed' and val>0: break
    return best

def profiles(d,score):
    out=[]; R,X0=d['R'],d['X0']
    for h,I in enumerate(d['groups']):
        groups=[sorted([i for i in I if (i in X0,i in R)==pair],key=lambda i:(-score[i],i)) for pair in [(True,True),(True,False),(False,True),(False,False)]]
        arr=[]
        for v in it.product(*(range(len(g)+1) for g in groups)):
            x=sum(v); t=max(x-len(X0&set(I)),0); r=v[2]+v[3]
            X=frozenset(i for g,j in zip(groups,v) for i in g[:j]); active=int(bool((X^(R&set(I)))))
            arr.append((X,x,t,d['ct']*t+d['cf']*r,active))
        out.append(sorted(arr,key=lambda p:(p[3]+d['a']*p[4],-sum(score[i] for i in p[0]),tuple(sorted(p[0])))))
    return out

def solve(d,mode):
    P=profiles(d,d['score']); N=sum(d['n']); k=len(d['R']); best=(0,None); leaves=nodes=0
    suffix=[0]*(len(P)+1)
    for h in range(len(P)-1,-1,-1): suffix[h]=suffix[h+1]+len(d['groups'][h])
    # Any extension must pay prefix action and at least one read in every prefix active district.
    def dfs(h,X,x,t,A,H):
        nonlocal best,leaves,nodes
        nodes+=1
        if x>k or x+suffix[h]<k or t>d['B'] or N-A-d['a']*H<=best[0]+TOL: return
        if h==len(P):
            leaves+=1; res=evaluate(X,d,mode)
            if res[0]>best[0]+TOL: best=res
            return
        for Y,y,u,c,j in P[h]: dfs(h+1,X|Y,x+y,t+u,A+c,H+j)
    dfs(0,frozenset(),0,0,0,0)
    return best,leaves,nodes

def complete(d,menu=None):
    N=sum(d['n']); k=len(d['R']); best=math.inf; found=None
    candidates=menu if menu is not None else (frozenset().union(*(p[0] for p in ps)) for ps in it.product(*profiles(d,d['truth'])) if sum(p[1] for p in ps)==k and sum(p[2] for p in ps)<=d['B'])
    for X in candidates:
        t,r,e,_,_=metrics(X,d,d['truth']); A=d['ct']*t+d['cf']*r
        if t<=d['B'] and e<=d['eps']+TOL and A<best: best=A; found=X
    return N+(best if found is not None else 0),found

def menu(d):
    X0,R=d['X0'],d['R']; k=len(R); M={X0,R}; q=[len(X0&set(I)) for I in d['groups']]
    for base,bonus in [(d['initial'],0),(d['score'],0),(d['score'],.01),(d['score'],.04)]:
        rank=lambda i:(base[i]+bonus*(i in X0),-i)
        X=frozenset(i for I,j in zip(d['groups'],q) for i in sorted(I,key=rank,reverse=True)[:j]); M.add(X)
        while True:
            a=min(X,key=rank); b=max(set(d['score'])-X,key=rank)
            if rank(b)<=rank(a): break
            X=(X-{a})|{b}; M.add(X)
    return sorted(M,key=lambda x:tuple(sorted(x)))

def best_quality(d):
    k=len(d['R']); q=[len(d['X0']&set(I)) for I in d['groups']]; prefix=[]
    for I in d['groups']:
        a=sorted((d['truth'][i] for i in I),reverse=True); prefix.append([sum(a[:x]) for x in range(len(a)+1)])
    return max(sum(p[x] for p,x in zip(prefix,xs))/k for xs in it.product(*(range(len(I)+1) for I in d['groups'])) if sum(xs)==k and sum(max(x-y,0) for x,y in zip(xs,q))<=d['B'])

def quality(res,ok,fallback,d,optimal):
    X=res[1][0] if ok else fallback
    if X is None: return '', '',False
    mean=sum(d['truth'][i] for i in X)/len(X); loss=metrics(X,d,d['truth'])[2]
    return loss, max(0,optimal-mean),X==d['R']

def run_plan(res,d,F):
    _,plan=res
    if plan is None: return F,False,False
    X,m=plan; t,r,e,w,b=metrics(X,d,d['score']); A=d['ct']*t+d['cf']*r; k=len(X); est=0
    for h,I in enumerate(d['groups']):
        plus=(d['R']-X)&set(I); minus=(X-d['R'])&set(I)
        def z(row): return len(row&plus)-len(row&minus)
        if not w[h]: continue
        p=d['pilot'][h]; fresh=d['remaining'][h][:m[h]]
        est+=(sum(map(z,p))+d['n'][h]*sum(map(z,fresh))/m[h])/d['T'][h]/k
    success=est+math.sqrt(LOG*vfun(w,d['n'],m))<=d['eps']+TOL
    loss=metrics(X,d,d['truth'])[2]
    return (A+d['a']*sum(m) if success else F+(d['a']-1)*sum(m)),success,success and loss>d['eps']+TOL

def instance(seed,H=2,P=5,nrange=(5,9),pilot=6):
    rng=random.Random(seed); groups=[list(range(h*P,(h+1)*P)) for h in range(H)]; n=[rng.randint(*nrange) for h in range(H)]; T=[x+pilot for x in n]; L=[rng.choice([1,2]) for h in groups]; score={}; initial={}; truth={}; pilots=[]; remaining=[]
    for h,I in enumerate(groups):
        weights=[rng.uniform(.15,2) for _ in I]; rows=[]
        for _ in range(T[h]):
            left=I.copy(); ww=weights.copy(); row=set()
            for __ in range(rng.randint(1,L[h])):
                j=rng.choices(range(len(left)),ww)[0]; row.add(left.pop(j)); ww.pop(j)
            rows.append(row)
        rng.shuffle(rows); pp=rows[:pilot]; pilots.append(pp); remaining.append(rows[pilot:]);
        for i in I:
            initial[i]=sum(i in r for r in pp[:pilot//2])/(pilot//2); score[i]=sum(i in r for r in pp)/pilot; truth[i]=sum(i in r for r in rows)/T[h]
    k=H*2; X0=frozenset(rng.sample(sum(groups,[]),k)); R=frozenset(sorted(score,key=lambda i:(-initial[i],i))[:k]); delta=.1
    beta=[min(1,math.sqrt(math.log(2*H*P/delta)/(2*pilot)))]*H
    return dict(groups=groups,n=n,T=T,L=L,score=score,initial=initial,truth=truth,X0=X0,R=R,B=rng.choice([0,1,2]),ct=rng.choice([.5,2,5]),cf=rng.choice([.5,2,5]),a=rng.choice([1,1.5,2]),eps=rng.choice([.05,.15,.25]),beta=beta,pilot=pilots,remaining=remaining)

def main():
    rows=[]; start=time.perf_counter()
    for idx in range(120):
        d=instance(62000+idx); allsets=[frozenset(x) for x in it.combinations(d['score'],len(d['R']))]; M=menu(d); F,FX=complete(d); F0,F0X=complete(d,allsets); FM,FMX=complete(d,M); optimal=best_quality(d); assert abs(F-F0)<TOL and (FX is None)==(F0X is None)
        for mode in ['fixed','scenario','calibrated']:
            res,leaves,nodes=solve(d,mode); oracle=max(evaluate(x,d,mode,True)[0] for x in allsets); assert abs(res[0]-oracle)<1e-8,(idx,mode,res,oracle)
            rm=max((evaluate(x,d,mode) for x in M),key=lambda x:x[0]); assert res[0]+TOL>=rm[0]
            cost,ok,err=run_plan(res,d,F); costm,okm,errm=run_plan(rm,d,FM)
            loss,regret,identity=quality(res,ok,FX,d,optimal); mloss,mregret,midentity=quality(rm,okm,FMX,d,optimal)
            rows.append(dict(tier='small',seed=62000+idx,mode=mode,oracle=oracle,score=res[0],menu_score=rm[0],leaves=leaves,nodes=nodes,all_subsets=len(allsets),complete=F,menu_complete=FM,global_feasible=FX is not None,menu_feasible=FMX is not None,reference_authorised=metrics(d['R'],d,d['score'])[0]<=d['B'],loss=loss,regret=regret,identity=identity,menu_loss=mloss,menu_regret=mregret,menu_identity=midentity,attempt_identity=res[1] is not None and res[1][0]==d['R'],attempt=res[1] is not None,success=ok,false_approval=err,cost=cost,menu_cost=costm))
    for idx in range(36):
        d=instance(63000+idx,H=3,P=7,nrange=(18,35),pilot=12); M=menu(d); F,FX=complete(d); FM,FMX=complete(d,M); optimal=best_quality(d)
        for mode in ['fixed','scenario','calibrated']:
            res,leaves,nodes=solve(d,mode); rm=max((evaluate(x,d,mode) for x in M),key=lambda x:x[0]); assert res[0]+TOL>=rm[0]; cost,ok,err=run_plan(res,d,F); costm,okm,errm=run_plan(rm,d,FM)
            loss,regret,identity=quality(res,ok,FX,d,optimal); mloss,mregret,midentity=quality(rm,okm,FMX,d,optimal)
            rows.append(dict(tier='medium',seed=63000+idx,mode=mode,oracle='',score=res[0],menu_score=rm[0],leaves=leaves,nodes=nodes,all_subsets=math.comb(21,6),complete=F,menu_complete=FM,global_feasible=FX is not None,menu_feasible=FMX is not None,reference_authorised=metrics(d['R'],d,d['score'])[0]<=d['B'],loss=loss,regret=regret,identity=identity,menu_loss=mloss,menu_regret=mregret,menu_identity=midentity,attempt_identity=res[1] is not None and res[1][0]==d['R'],attempt=res[1] is not None,success=ok,false_approval=err,cost=cost,menu_cost=costm))
    path=Path(__file__).with_name('global_results.csv');
    with path.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for tier in ['small','medium']:
        for mode in ['fixed','scenario','calibrated']:
            rr=[r for r in rows if r['tier']==tier and r['mode']==mode]; print(tier,mode,'n',len(rr),'attempt',sum(r['attempt'] for r in rr),'success',sum(r['success'] for r in rr),'false',sum(r['false_approval'] for r in rr),'strict planning gain',sum(r['score']>r['menu_score']+TOL for r in rr),'mean score',round(st.mean(r['score'] for r in rr),3),'mean menu score',round(st.mean(r['menu_score'] for r in rr),3),'mean realized cost',round(st.mean(r['cost'] for r in rr),3),'mean F',round(st.mean(r['complete'] for r in rr),3),'mean leaves',round(st.mean(r['leaves'] for r in rr),1),'better full-info cost',sum(r['complete']<r['menu_complete']-TOL for r in rr),'different full-info cost',sum(abs(r['complete']-r['menu_complete'])>TOL for r in rr))
    print('seconds',time.perf_counter()-start)
if __name__=='__main__': main()
