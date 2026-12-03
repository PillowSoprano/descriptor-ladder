import sys, numpy as np, pandas as pd
def reach(n, e, target):
    n=np.asarray(n,float); e=np.asarray(e,float)
    if e[-1] > target: return np.nan
    i=np.flatnonzero(e<=target)[0]
    if i==0: return n[0]
    x0,x1=np.log(n[i-1]),np.log(n[i]); y0,y1=np.log(e[i-1]),np.log(e[i])
    return float(np.exp(x0+(np.log(target)-y0)*(x1-x0)/(y1-y0)))
def table(df, col):
    out=[]
    for seed,g in df.groupby("seed"):
        tgt=g[(g.strategy=="mp_order")&(g.n_computed==1094)][col].iloc[0]
        r={"seed":seed,"MP error":tgt}
        for s in ("random","balanced","vopt_ridge","vopt_prior"):
            h=g[g.strategy==s].sort_values("n_computed"); r[s]=reach(h.n_computed,h[col],tgt)
        out.append(r)
    return pd.DataFrame(out)
if __name__=="__main__":
    df=pd.read_csv(sys.argv[1])
    if "part" in df: df=df[df.part=="replay"]
    for col in ("heat_of_formation|prior","volume_per_fu|prior"):
        print(col); print(table(df,col).round(3).to_string(index=False))
