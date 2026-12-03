"""Corank and min-norm response error against theta = f*sqrt(n) on n x n x 7 Castelli subgrids."""
import sys, numpy as np, pandas as pd
df=pd.read_parquet(sys.argv[1]); out=sys.argv[2]
def grid(nsub):
    A=sorted(df.site_A.unique())[:nsub]; B=sorted(df.site_B.unique())[:nsub]
    d=df[df.site_A.isin(A)&df.site_B.isin(B)].reset_index(drop=True)
    X=sorted(d.site_X.unique()); nA,nB,nX=len(A),len(B),len(X)
    a=d.site_A.map({k:i for i,k in enumerate(A)}).to_numpy(); b=d.site_B.map({k:i for i,k in enumerate(B)}).to_numpy(); x=d.site_X.map({k:i for i,k in enumerate(X)}).to_numpy()
    cols=[a,nA+b,2*nA+x,2*nA+nX+a*nB+b,2*nA+nX+nA*nB+a*nX+x,2*nA+nX+nA*nB+nA*nX+b*nX+x]
    P=2*nA+nX+nA*nB+nA*nX+nB*nX+1; Z=np.zeros((len(d),P)); r=np.arange(len(d)); Z[:,-1]=1
    for c in cols: Z[r,c]=1
    return d,Z,a,x
rows=[]
plan={14:(np.round(np.arange(0.40,1.61,0.05),3),5),26:(np.round(np.arange(0.40,1.61,0.05),3),4),
      52:(np.array([0.45,0.55,0.62,0.68,0.72,0.75,0.78,0.80,0.83,0.87,0.95,1.05,1.20,1.40]),3)}
for n in (14,26,52):
    d,Z,a,x=grid(n); N=len(d); pid=np.linalg.matrix_rank(Z)
    ths,ns=plan[n]
    for s in range(ns):
        rng=np.random.default_rng(1000*n+s); test=rng.random(N)<0.25; tc=np.flatnonzero(test)
        g=pd.DataFrame({"i":tc,"g":a[tc]*7+x[tc]}).groupby("g").i.apply(np.array)
        P=np.array([(L[i],L[j]) for L in g for i in range(len(L)) for j in range(i+1,len(L))])
        if len(P)>20000: P=P[rng.choice(len(P),20000,replace=False)]
        pool=np.flatnonzero(~test); order=rng.permutation(pool)
        for th in ths:
            m=int(round(th/np.sqrt(n)*N))
            if m>len(pool): continue
            S=order[:m]; U,sv,Vt=np.linalg.svd(Z[S],full_matrices=False); k=sv>1e-9*sv[0]
            rec={"n":n,"seed":s,"theta":th,"n_obs":m,"n_over_p":m/pid,"corank_over_n":(m-k.sum())/n,"smin":sv[k].min()}
            for nm in ("heat_of_formation","volume_per_fu"):
                t=d[nm].to_numpy(float); beta=Vt[k].T@((U[:,k].T@t[S])/sv[k]); pr=Z@beta
                rec[nm]=np.mean(np.abs((pr[P[:,0]]-pr[P[:,1]])-(t[P[:,0]]-t[P[:,1]])))
            rows.append(rec)
        pd.DataFrame(rows).to_csv(out,index=False); print(n,s,flush=True)
print("done")
