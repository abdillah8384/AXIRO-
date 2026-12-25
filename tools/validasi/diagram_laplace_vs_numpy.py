"""Diagram blok acak dibandingkan dengan penyelesaian aljabar diagram memakai NumPy.
Pakai: AXIRO=jalur/ke/axiro python diagram_laplace_vs_numpy.py 0 250   (benih awal dan akhir; perlu numpy dan scipy)"""
import os, tempfile
import random,subprocess,numpy as np,re,sys
bad=0
def poly(r,n): return [round(r.uniform(.3,3),2) for _ in range(n+1)]
def ptx(p): return "("+" + ".join(f"{c}*s^{len(p)-1-i}" if len(p)-1-i else str(c) for i,c in enumerate(p))+")"
progs=[]
def make(seed):
    r=random.Random(seed);ni=r.randint(1,3);ns=r.randint(2,7)
    inp=[f"r{i}" for i in range(ni)];sg=[f"q{i}" for i in range(ns)]
    L=["diagram D"," input "+", ".join(inp)];eqs=[]
    for i in range(ns):
        terms=[]
        src=[(sg[i-1] if i else inp[0])]+[r.choice(inp+sg) for _ in range(r.randint(0,2))]
        src=[q for k,q in enumerate(src) if q!=sg[i] or 1][:3]
        for q in dict.fromkeys(src):
            sgn=r.choice([1,1,-1]);kind=r.random()
            if kind<.35: n,d=[1.],[1.]
            else: d=poly(r,r.randint(1,2));n=poly(r,r.randint(0,len(d)-2+(r.random()<.2)))
            terms.append((sgn,n,d,q))
        if len(terms)==1 and terms[0][1]==[1.] and terms[0][2]==[1.]: a,_,_,q=terms[0]; terms=[(a,[1.5],[1.],q)]
        eqs.append(terms)
        if len(terms)==1 and terms[0][1]==[1.] and terms[0][2]==[1.] and terms[0][0]==1 and terms[0][3]==sg[i]: return None
        L.append(f" {sg[i]} = "+" ".join(("- " if a<0 else "+ " if k else "")+(q if n==[1.] and d==[1.] else f"{ptx(n)}/{ptx(d)}*{q}") for k,(a,n,d,q) in enumerate(terms)))
    L.append("end");return inp,sg,eqs,"\n".join(L)
A=os.environ.get('AXIRO','axiro'); TMP=tempfile.mkdtemp()
cnt=dict(ok=0,err=0,skip=0,loop=0)
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    m=make(seed)
    if not m: continue
    inp,sg,eqs,t=m;r=random.Random(seed+9);y=r.choice(sg);u=inp[0];w=round(r.uniform(.2,5),2);c=r.choice(sg)
    def sol(s,inj=None):
        n=len(sg);M=np.eye(n,dtype=complex);b=np.zeros(n,complex);cc=np.zeros(n,complex)
        for i,T in enumerate(eqs):
            for a,nn,d,q in T:
                g=a*np.polyval(nn,s)/np.polyval(d,s)
                if q in sg:
                    if inj==q: cc[i]+=g
                    else: M[i,sg.index(q)]-=g
                elif q==u: b[i]+=g
        return M,b,cc
    s=1j*w;M,b,_=sol(s);al=abs(np.linalg.det(M))
    if al<1e-9: continue
    exp=np.linalg.solve(M,b)[sg.index(y)]
    M2,_,cc=sol(s,c)
    if abs(np.linalg.det(M2))<1e-9: continue
    L=-np.linalg.solve(M2,cc)[sg.index(c)]
    src=t+f"\nprint(\"T\", transfer_formula(D, \"{y}\", \"{u}\"))\nh = freqresp(transfer(D, \"{y}\", \"{u}\"), [{w}])\nprint(\"H\", h.re*1000000, h.im*1000000)\nh = freqresp(open_loop(D, \"{c}\"), [{w}])\nprint(\"L\", h.re*1000000, h.im*1000000)\nfigure \"x\"\n blocks D\nend\n"
    open(f'{TMP}/d.axr','w').write(src)
    p=subprocess.run([A,'run',f'{TMP}/d.axr'],capture_output=True,text=True,timeout=60);o=p.stdout+p.stderr
    f=re.search(r"^T (.*)$",o,re.M);h=re.search(r"^H (\S+) (\S+)$",o,re.M);l=re.search(r"^L (\S+) (\S+)$",o,re.M)
    if not h:
        n9=1e9;M9,_,_=sol(n9);cnt['err']+=1
        if abs(np.linalg.det(M9))>1e-6: print(seed,[x for x in o.split("\n") if x][:2])
        continue
    hv=complex(float(h[1].strip('[]')),float(h[2].strip('[]')))*1e-6;tv=eval(f[1].replace('^','**'),{'s':s})
    e1=abs(hv-exp)/(1e-6+abs(exp));e2=abs(tv-exp)/(1e-6+abs(exp))
    if e1>1e-5 or e2>1e-3: print("BAD",seed,exp,hv,tv);bad+=1
    if l:
        lv=complex(float(l[1].strip('[]')),float(l[2].strip('[]')))*1e-6;cnt['loop']+=1
        if abs(lv-L)/(1e-6+abs(L))>1e-5: print("BADL",seed,L,lv);bad+=1
    elif 'tidak berada di dalam loop' not in o or abs(L)>1e-9: print("L?",seed,L,o[-200:]);bad+=1
    cnt['ok']+=1
print(cnt,"bad",bad)
