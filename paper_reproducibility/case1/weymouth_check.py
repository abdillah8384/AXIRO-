"""Check whether the Weymouth equations raise the Stage 1 gas cost.
Usage: python weymouth_check.py <path to scuc_gas_pyomo.py> <json written by stage1_pyomo.py>
Needs: numpy, scipy
"""
import json,sys,numpy as np,re
from scipy.optimize import linprog
src=open(sys.argv[1],encoding='utf-8').read()
exec(src[:src.index('# --- Build Pyomo')].replace('import pyomo.environ as pyo',''))
N=list(NDATA); ix={n:i for i,n in enumerate(N)}; P=list(ADATA); fr=[ix[p[1]] for p in P]; to=[ix[p[2]] for p in P]
act=[ADATA[p][0] for p in P]; C=np.array([ADATA[p][1] for p in P]); nn,np_=20,24
sup=np.array([NDATA[n]['sup'] for n in N]);c=np.array([35315*NDATA[n]['c'] for n in N]);lo=np.array([NDATA[n]['plo']**2 for n in N]);hi=np.array([NDATA[n]['pup']**2 for n in N])
fm=np.sqrt(C*(hi[fr]-lo[fr]))
M=np.zeros((nn,np_))
for p in range(np_): M[fr[p],p]=1; M[to[p],p]=-1
def hour(d,wey=True,f0=None,rounds=60,tr0=20):
    # vars sg, pi, f, s+, s-
    n=nn+nn+3*np_
    cost=np.r_[c,np.zeros(nn+np_),1e7*np.ones(2*np_)]
    f0=np.ones(np_) if f0 is None else f0.copy(); tr=tr0; best=None
    for k in range(rounds if wey else 1):
        Aeq=np.zeros((nn,n));Aeq[:,:nn]=-np.eye(nn);Aeq[:,2*nn:2*nn+np_]=M;beq=-d
        flo=np.array([0 if a else -b for a,b in zip(act,fm)]);fhi=fm.copy()
        Ae=[Aeq];be=[beq];Au=[];bu=[]
        if wey:
            flo=np.maximum(flo,f0-tr);fhi=np.minimum(fhi,f0+tr)
            for p in range(np_):
                r=np.zeros(n);r[2*nn+p]=2*abs(f0[p]) if abs(f0[p])>1e-4 else 2e-4;r[nn+fr[p]]-=C[p];r[nn+to[p]]+=C[p]
                if act[p]==0: r[2*nn+np_+p]=1;r[2*nn+2*np_+p]=-1;Ae.append(r[None]);be.append([f0[p]*abs(f0[p])])
                else: r[2*nn+np_+p]=1;Au.append(-r);bu.append(-f0[p]**2)
        b=[(0,s) for s in sup]+list(zip(lo,hi))+list(zip(flo,fhi))+[(0,None)]*(2*np_)
        R=linprog(cost,A_eq=np.vstack(Ae),b_eq=np.concatenate(be),A_ub=np.array(Au) if Au else None,b_ub=bu if Au else None,bounds=b)
        if R.status: return None
        x=R.x;f=x[2*nn:2*nn+np_];pi=x[nn:2*nn];g=c@x[:nn]
        if not wey: return g,0,f
        dp=C*(pi[fr]-pi[to]); res=np.where(act,np.maximum(0,dp-f*f),abs(f*abs(f)-dp)).max()
        done=res<1e-7 and best is not None and abs(best[0]-g)<1e-3
        if res<1e-6 and (best is None or g<best[0]): best=(g,res,f)
        if done: break
        f0=f; tr=max(tr*.75,1e-3) if res>1e-7 else tr*.75
    return best if best else (g,res,f,'NOTCONV')
S=json.load(open(sys.argv[2]))
tot=[0,0];worst=0
for t in range(24):
    d=np.array([WDG[t+1]*NDATA[n]['Sd'] for n in N])
    for n,g in GELINK: d[ix[n]]+=S['Pg'][g][t]*GD[g]['b']*100/35315
    rel=hour(d,False); outs=[hour(d,True,f0) for f0 in (None,rel[2],rel[2]*.5,np.sign(rel[2])*3)]
    ok=[o for o in outs if o and len(o)==3]
    if not ok: print(t+1,'NO CONVERGED',rel[0],[(o[0],o[1]) if o else None for o in outs]); continue
    b=min(ok,key=lambda o:o[0]); tot[0]+=rel[0];tot[1]+=b[0];worst=max(worst,b[1])
    print(t+1,'relaxed %.1f weymouth-feasible %.1f diff %.2f res %.1e'%(rel[0],b[0],b[0]-rel[0],b[1]),[round(o[0]-rel[0],1) for o in ok])
print('sum relaxed %.2f weymouth %.2f diff %.2f worst res %.1e; stage1 gas %.2f; nongas %.2f; full cost %.2f'%(tot[0],tot[1],tot[1]-tot[0],worst,S['gas'],S['nongas'],S['nongas']+tot[1]))
