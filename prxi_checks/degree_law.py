import sys, numpy as np, pandas as pd
repo=sys.argv[1]
ew=pd.read_csv(f"{repo}/data/raw/emery_wolverton/abo3_perovskites.csv")
ew=ew.rename(columns={"Formation energy [eV/atom]":"y"})
ew["y"]=pd.to_numeric(ew["y"],errors="coerce"); ew=ew.dropna(subset=["y"]).reset_index(drop=True)
As=sorted(ew.A.unique()); Bs=sorted(ew.B.unique()); ia={a:i for i,a in enumerate(As)}; ib={b:i for i,b in enumerate(Bs)}
a=ew.A.map(ia).to_numpy(); b=ew.B.map(ib).to_numpy(); y=ew.y.to_numpy(); n=len(ew); nA,nB=len(As),len(Bs)
print("grid",n,nA,nB)
# additive fit on the complete grid -> variance split
X=np.zeros((n,1+nA+nB)); X[:,0]=1; X[np.arange(n),1+a]=1; X[np.arange(n),1+nA+b]=1
coef=np.linalg.lstsq(X,y,rcond=None)[0]; res=y-X@coef
al=coef[1:1+nA]-coef[1:1+nA].mean(); be=coef[1+nA:]-coef[1+nA:].mean()
s2=res.var(); tA=al.var(); tB=be.var()
print(f"var: A {tA:.3f} B {tB:.3f} residual(interaction) {s2:.3f}  share add {(tA+tB)/(tA+tB+s2):.2f}")
mp=pd.read_csv(f"{repo}/reports/mp_perovskite_compositions.csv"); mp=mp[mp.X=="O"]
key={(x,z):i for i,(x,z) in enumerate(zip(ew.A,ew.B))}
mpi=np.array(sorted({key[(x,z)] for x,z in zip(mp.A,mp.B) if (x,z) in key})); print("MP in grid",len(mpi))
inmp=np.zeros(n,bool); inmp[mpi]=True
def deg(S): return np.bincount(a[S],minlength=nA), np.bincount(b[S],minlength=nB)
def HA(d,k=0.0):
    d=d+k; return (len(d)/np.sum(1/d))/d.mean() if (d>0).all() else 0.0
dA,dB=deg(mpi)
print("MP degrees A: zeros",(dA==0).sum(),"<=2",(dA<=2).sum(),"median",np.median(dA),"max",dA.max(),"| B: zeros",(dB==0).sum(),"<=2",(dB<=2).sum(),"median",np.median(dB),"max",dB.max())
rng=np.random.default_rng(1); rs=rng.choice(n,1094,replace=False); rA,rB=deg(rs)
print("random-1094 degrees A: min",rA.min(),"median",np.median(rA),"max",rA.max(),"| B: min",rB.min(),"median",np.median(rB),"max",rB.max())
for k in (0.5,1,2): print(f"H/A (d+{k}): MP A {HA(dA,k):.2f} B {HA(dB,k):.2f} | random A {HA(rA,k):.2f} B {HA(rB,k):.2f}")
# exact additive posterior variance of test substitution responses, from the composition list only
def post(S):
    Xs=X[S]; P=np.diag(np.r_[1e-8,np.full(nA,s2/tA),np.full(nB,s2/tB)])
    return s2*np.linalg.inv(Xs.T@Xs+P)
def vbar(Sig,test):
    T=np.zeros((nA,nB)); T[a[test],b[test]]=1
    CB=T.T@T; CA=T@T.T; np.fill_diagonal(CB,0); np.fill_diagonal(CA,0)
    SA=Sig[1:1+nA,1:1+nA]; SB=Sig[1+nA:,1+nA:]
    vA=(CA*(np.diag(SA)[:,None]+np.diag(SA)[None,:]-2*SA)).sum()/2; vB=(CB*(np.diag(SB)[:,None]+np.diag(SB)[None,:]-2*SB)).sum()/2
    return (vA+vB)/((CA.sum()+CB.sum())/2)
def approx(S,test):   # local degree law: var(e_i-e_j) ~ s2/(d_i+k_i)+s2/(d_j+k_j)
    T=np.zeros((nA,nB)); T[a[test],b[test]]=1
    CB=T.T@T; CA=T@T.T; np.fill_diagonal(CB,0); np.fill_diagonal(CA,0)
    d1,d2=deg(S); rA_=s2/(d1+s2/tA); rB_=s2/(d2+s2/tB)
    return ((CA.sum(1)*rA_).sum()+(CB.sum(1)*rB_).sum())/((CA.sum()+CB.sum())/2)
budgets=[100,200,300,400,500,700,900,1094]; out=[]
for seed in range(8):
    rng=np.random.default_rng(seed); outside=np.flatnonzero(~inmp)
    test=rng.choice(outside,int(round(0.25*n)),replace=False); tm=np.zeros(n,bool); tm[test]=True; pool=np.flatnonzero(~tm)
    perm=rng.permutation(pool)
    row={"seed":seed,"MP":vbar(post(mpi),test),"MP_approx":approx(mpi,test)}
    for nb in budgets: row[f"r{nb}"]=vbar(post(perm[:nb]),test)
    row["r1094_approx"]=approx(perm[:1094],test)
    # balanced degree design of 1094
    cA=np.zeros(nA);cB=np.zeros(nB);av=np.ones(len(pool),bool);pick=[]
    for _ in range(1094):
        load=np.where(av,cA[a[pool]]+cB[b[pool]]+1e-6*rng.random(len(pool)),np.inf);j=int(np.argmin(load));pick.append(pool[j]);av[j]=False;cA[a[pool[j]]]+=1;cB[b[pool[j]]]+=1
    row["bal1094"]=vbar(post(np.array(pick)),test)
    out.append(row)
o=pd.DataFrame(out); m=o.median()
print("\nmean posterior variance of a test response, additive part only (eV^2/atom^2), median over 8 test draws")
print(m.round(4).to_string())
vals=np.array([m[f"r{nb}"] for nb in budgets]); neff=np.exp(np.interp(np.log(m.MP),np.log(vals[::-1]),np.log(np.array(budgets)[::-1],dtype=float)))
print(f"\nn_eff of MP's 1,094 from the composition list alone (additive variance): {neff:.0f}")
per=[]
for _,r in o.iterrows():
    v=np.array([r[f'r{nb}'] for nb in budgets]); per.append(np.exp(np.interp(np.log(r.MP),np.log(v[::-1]),np.log(np.array(budgets,float)[::-1]))))
print("per test draw:",np.round(per).astype(int))
# predicted MAE of a response for free effects: irreducible 2*s2 (two unseen interactions) + additive variance
pm=lambda v: np.sqrt(2/np.pi)*np.sqrt(2*s2+v)
print("\npredicted MAE (Gaussian) free effects:  MP %.3f | random "%pm(m.MP)+" ".join(f"{nb}:{pm(m[f'r{nb}']):.3f}" for nb in budgets))
print("irreducible floor sqrt(2/pi)*sqrt(2 s2) = %.3f"%pm(0))
