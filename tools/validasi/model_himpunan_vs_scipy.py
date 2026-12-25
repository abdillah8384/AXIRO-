"""Model acak dengan himpunan dan indeks dibandingkan dengan scipy.optimize.milp (HiGHS).
Pakai: AXIRO=jalur/ke/axiro python model_himpunan_vs_scipy.py 0 250   (benih awal dan akhir; perlu numpy dan scipy)"""
import os, tempfile
import random, subprocess, sys, re, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
A=os.environ.get('AXIRO','axiro'); TMP=tempfile.mkdtemp()
class M:
    def __init__(s): s.lo=[];s.hi=[];s.int=[];s.rows=[];s.c={}
    def v(s,l,h,i=0): s.lo.append(l);s.hi.append(h);s.int.append(i);return len(s.lo)-1
    def row(s,t,l,h):
        d={}
        for i,a in t: d[i]=d.get(i,0)+a
        s.rows.append((d,l,h))
    def obj(s,t):
        for i,a in t: s.c[i]=s.c.get(i,0)+a
    def solve(s):
        n=len(s.lo);A=lil_matrix((max(1,len(s.rows)),n));l=[-np.inf]*max(1,len(s.rows));h=[np.inf]*max(1,len(s.rows))
        for k,(d,a,b) in enumerate(s.rows):
            for i,x in d.items(): A[k,i]=x
            l[k]=a;h[k]=b
        c=np.zeros(n)
        for i,a in s.c.items(): c[i]=a
        return milp(c,constraints=LinearConstraint(A.tocsr(),l,h),bounds=Bounds(s.lo,s.hi),integrality=s.int,options={'mip_rel_gap':1e-9})
INF=np.inf
def trial(seed):
    r=random.Random(seed); ni=r.randint(2,4); nt=r.randint(2,5); off=r.choice([0,1,5])
    names=r.random()<.5
    I=[f'"u{k}"' for k in range(ni)] if names else [str(off+k) for k in range(ni)]
    T=list(range(1,nt+1))
    J=[(a,b) for a in range(ni) for b in range(ni) if a!=b and r.random()<.6] or [(0,1)]
    ci=[r.randint(1,9) for _ in I]; D=[r.randint(2,12) for _ in T]; up=[r.randint(5,14) for _ in I]
    cj={j:r.randint(-3,6) for j in J}; B=50
    m=M(); src=[]
    x={(i,t):m.v(0,up[i]) for i in range(ni) for t in T}
    f={(j,t):m.v(0,4,1) for j in J for t in T}
    src.append(f'ci={ci}\nD={D}\nup={up}\ncj=[{",".join(f"[{I[a]},{I[b]},{cj[a,b]}]" for a,b in J)}]')
    src.append('model M')
    src.append(' set I = {'+','.join(I)+'}' if names or r.random()<.5 else f' set I = {off}..{off+ni-1}')
    src.append(f' set T = 1..{nt}')
    src.append(' set J in I*I = {'+','.join(f'({I[a]},{I[b]})' for a,b in J)+'}')
    src.append(' param ci[I]\n param D[T]\n param up[I]\n param c[(a,b) in J] from cj')
    src.append(' var x[i in I, t in T] in 0..up[i]\n var f[J, T] integer in 0..4')
    ob=['sum[i in I, t in T] ci[i]*x[i,t]','sum[(a,b) in J, t in T] c[a,b]*f[a,b,t]']
    for (i,t),v in x.items(): m.obj([(v,ci[i])])
    for (j,t),v in f.items(): m.obj([(v,cj[j])])
    cs=[]
    cs.append(' beban[t in T]: sum[i in I] x[i,t] >= D[t]')
    for t in T: m.row([(x[i,t],1) for i in range(ni)],D[t-1],INF)
    cs.append(' arus[i in I, t in T]: x[i,t] + sum[(k,i) in J] f[k,i,t] - sum[(i,k) in J] f[i,k,t] >= 0.5*sum[k in I | k != i] 1 - 1')
    for i in range(ni):
        for t in T: m.row([(x[i,t],1)]+[(f[j,t],1) for j in J if j[1]==i]+[(f[j,t],-1) for j in J if j[0]==i],.5*(ni-1)-1,INF)
    if r.random()<.6:
        R=r.randint(2,6); k=r.choice(['cond','else','wrap'])
        if k=='cond':
            cs.append(f' ramp[i in I, t in T | t > first(T)]: -{R} <= x[i,t] - x[i,prev(T,t)] <= {R}')
            for i in range(ni):
                for t in T[1:]: m.row([(x[i,t],1),(x[i,t-1],-1)],-R,R)
        elif k=='else':
            cs.append(f' ramp[i in I, t in T]: x[i,t] <= (x[i,t-1] else 3) + {R}')
            for i in range(ni):
                for t in T: m.row([(x[i,t],1)]+([(x[i,t-1],-1)] if t>1 else []),-INF,R+(0 if t>1 else 3))
        else:
            cs.append(f' ramp[i in I, t in T]: x[i,t] <= x[i,wrap(T,t,-1)] + {R}')
            for i in range(ni):
                for t in T: m.row([(x[i,t],1),(x[i,T[t-2]],-1)],-INF,R)
    if r.random()<.5: # indicator
        src.append(' var b[I] binary'); b=[m.v(0,1,1) for _ in I]; q=r.randint(3,8)
        op=r.choice(['>=','<=']); v=r.choice([0,1])
        cs.append(f' kait[i in I, t in T | ord(T,t) <= 2]: b[i] == {v} -> x[i,t] {op} {q}')
        cs.append(f' pil: sum[i in I] b[i] == 1')
        m.row([(z,1) for z in b],1,1)
        for i in range(ni):
            for t in T[:2]:
                on=[(b[i],1)] if v else [(b[i],-1)]; k0=0 if v else 1  # active = k0+on
                # x>=q*active / x<=q+B(1-active)
                if op=='>=': m.row([(x[i,t],1)]+[(z,-B*a) for z,a in on],q-B+B*k0,INF)
                else: m.row([(x[i,t],1)]+[(z,B*a) for z,a in on],-INF,q+B-B*k0)
        if r.random()<.6: # binary * cont in objective
            w=r.randint(-3,3); ob.append(f'({w})*sum[i in I] b[i]*x[i,1]')
            for i in range(ni):
                p=m.v(0,up[i]); m.obj([(p,w)]); m.row([(p,1),(b[i],-up[i])],-INF,0); m.row([(p,1),(x[i,1],-1)],-INF,0); m.row([(p,1),(x[i,1],-1),(b[i],-up[i])],-up[i],INF)
    if r.random()<.5: # minmax cost
        w=r.randint(1,5); ob.append(f'{w}*max[i in I, t in T] x[i,t]'); p=m.v(0,INF); m.obj([(p,w)])
        for v in x.values(): m.row([(p,1),(v,-1)],0,INF)
    if r.random()<.35: # reward max (nonconvex)
        w=r.randint(1,3); ob.append(f'- {w}*max(x[{I[0]},1], x[{I[1]},1], 2)')
        p=m.v(0,B); m.obj([(p,-w)]); z=[m.v(0,1,1) for _ in range(3)]; m.row([(k,1) for k in z],1,1)
        m.row([(p,1),(x[0,1],-1),(z[0],B)],-INF,B);m.row([(p,1),(x[1,1],-1),(z[1],B)],-INF,B);m.row([(p,1),(z[2],B)],-INF,B+2)
    if r.random()<.4: # semi
        a,h=r.randint(2,4),r.randint(5,9); src.append(f' var s[I] semi in {a}..{h}'); s=[m.v(0,h) for _ in I]; need=r.randint(1,12)
        w=r.randint(1,4); ob.append(f'{w}*sum[i in I] s[i]'); cs.append(f' semi1: sum[i in I] s[i] + x[{I[0]},1] >= {need}')
        for v in s:
            u=m.v(0,1,1); m.row([(v,1),(u,-a)],0,INF); m.row([(v,1),(u,-h)],-INF,0); m.obj([(v,w)])
        m.row([(v,1) for v in s]+[(x[0,1],1)],need,INF)
    if r.random()<.4: # or
        a,b2=r.randint(3,6),r.randint(3,6); cs.append(f' atau[i in I]: x[i,1] >= {a} or x[i,{nt}] >= {b2}')
        for i in range(ni):
            z=m.v(0,1,1); m.row([(x[i,1],1),(z,-a)],0,INF); m.row([(x[i,nt],1),(z,b2)],b2,INF)
    if r.random()<.4: # soft eq
        w=r.randint(1,6); q=r.randint(2,30); cs.append(f' lunak[t in T]: sum[i in I] x[i,t] == {q} soft {w}')
        for t in T:
            p,n=m.v(0,INF),m.v(0,INF); m.obj([(p,w),(n,w)]); m.row([(x[i,t],1) for i in range(ni)]+[(p,-1),(n,1)],q,q)
    if r.random()<.4: # abs
        w=r.randint(1,4); ob.append(f'{w}*sum[t in T] abs(x[{I[0]},t] - 4)')
        for t in T:
            p=m.v(0,INF); m.obj([(p,w)]); m.row([(p,1),(x[0,t],-1)],-4,INF); m.row([(p,1),(x[0,t],1)],4,INF)
    if r.random()<.4: # pwl
        X=[0,3,7,20]; Y=[0]+[r.randint(-15,15) for _ in range(3)]
        src.insert(0,f'PX={X}\nPY={Y}'); ob.append(f'pwl(x[{I[1]},{nt}], PX, PY)')
        l=[m.v(0,1) for _ in X]; z=[m.v(0,1,1) for _ in range(3)]
        m.row([(k,1) for k in l],1,1); m.row([(k,1) for k in z],1,1); m.row([(k,a) for k,a in zip(l,X)]+[(x[1,nt],-1)],0,0)
        for k in range(4): m.row([(l[k],1)]+[(z[q],-1) for q in (k-1,k) if 0<=q<3],-INF,0)
        m.obj([(k,a) for k,a in zip(l,Y)])
    r.shuffle(cs)
    src.append(' min '+'  + '.join(ob).replace('+ - ','- ')); src+=cs+['end','s = solve(M)','print("R", s.status)','if s.status == "optimal"','print("O", s.obj, s.viol)','end']
    res=m.solve(); t='\n'.join(src); open(f'{TMP}/{seed}.axr','w').write(t)
    o=subprocess.run([A,'run',f'{TMP}/{seed}.axr'],capture_output=True,text=True,timeout=100).stdout
    st=re.search(r'^R (\S+)',o,re.M); st=st and st[1]
    if res.status==2: ok=st=='infeasible'; ref='infeasible'
    else:
        ref=res.fun; g=re.search(r'^O (\S+)',o,re.M); ok=bool(g) and st=='optimal' and abs(float(g[1])-ref)<1e-4*(1+abs(ref))
    if not ok: print('BAD',seed,ref,o[:300])
    return ok,res.status==2
a,b=int(sys.argv[1]),int(sys.argv[2]); R=[trial(k) for k in range(a,b)]
print(sum(x for x,_ in R),'/',len(R),'infeasible',sum(y for _,y in R))
