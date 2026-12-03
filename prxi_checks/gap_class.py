"""Classify the 15,858 uncomputed candidates and the rule's first 200 by the gap each would close."""
import sys, itertools, os
import numpy as np, pandas as pd
R=sys.argv[1]; os.chdir(R); sys.path.insert(0,R+"/scripts"); sys.path.insert(0,R+"/src")
import mp_next as M
from pymatgen.core.periodic_table import Element
comp=M.mp_computed(); drop=comp.A.isin(M.NON_CATION|M.RADIOACTIVE)|comp.B.isin(M.NON_CATION|M.RADIOACTIVE)
comp=comp[~drop].reset_index(drop=True); keys=set(map(tuple,comp.values))
lv={"A":sorted(comp.A.unique()),"B":sorted(comp.B.unique()),"X":sorted(comp.X.unique())}
rc={e:float(Element(e).average_cationic_radius) for e in set(lv["A"])|set(lv["B"])}
ra={x:float(Element(x).average_anionic_radius) for x in lv["X"]}; ra["H"]=1.40
geom=lambda a,b,x:((rc[a]+ra[x])/(np.sqrt(2)*(rc[b]+ra[x])),rc[b]/ra[x])
tm=np.array([geom(a,b,x) for a,b,x in keys]); tlo,thi=np.quantile(tm[:,0],[.05,.95]); mlo,mhi=np.quantile(tm[:,1],[.05,.95])
target={(a,b,x) for a,b,x in itertools.product(lv["A"],lv["B"],lv["X"]) if a!=b and tlo<=geom(a,b,x)[0]<=thi and mlo<=geom(a,b,x)[1]<=mhi}
cand=sorted(target-keys); print("candidates",len(cand),"computed inside",len(target&keys))
dA=comp.A.value_counts(); dB=comp.B.value_counts()
AB={(a,b) for a,b,_ in keys}; AX={(a,x) for a,_,x in keys}; BX={(b,x) for _,b,x in keys}
def cls(a,b,x):
    dA_=dA.get(a,0); dB_=dB.get(b,0)
    if dA_==0 or dB_==0: return "3 missing element"
    if dA_<=2 or dB_<=2: return "2 weak link (element computed 1-2 times)"
    if (a,b) not in AB: return "1 missing pair: A-B"
    if (a,x) not in AX or (b,x) not in BX: return "1 missing pair: element-anion only"
    return "none: all pairs computed"
c=pd.Series([cls(*k) for k in cand]).value_counts(normalize=True)
r=pd.read_csv("reports/experiments/mp_next_ranked.csv")
r200=pd.Series([cls(a,b,x) for a,b,x in zip(r.site_A,r.site_B,r.X)])
out=pd.DataFrame({"all uncomputed candidates (%)":(c*100).round(1),"rule's first 200 (n)":r200.value_counts(),"rule's first 200 (%)":(r200.value_counts(normalize=True)*100).round(1)}).fillna(0)
print(out.to_string())
# variance share removed by class among first 200
sh=r.variance_removed_share.groupby(r200.values).sum(); print((sh/sh.sum()*100).round(1).to_string())
print("first 20:",[f"{f}:{cls(a,b,x)[0]}" for f,a,b,x in zip(r.formula[:20],r.site_A[:20],r.site_B[:20],r.X[:20])])
a,b,x=r.site_A[0],r.site_B[0],r.X[0]
print("rank1",r.formula[0],"dA",dA.get(a,0),"dB",dB.get(b,0),"AB",(a,b) in AB,"AX",(a,x) in AX,"BX",(b,x) in BX)
def nmiss(a,b,x): return int((a,b) not in AB)+int((a,x) not in AX)+int((b,x) not in BX)
cm=pd.Series([nmiss(*k) for k in cand]).value_counts(normalize=True).sort_index()*100
rm=pd.Series([nmiss(a,b,x) for a,b,x in zip(r.site_A,r.site_B,r.X)]).value_counts().sort_index()
print("missing pairs per composition | candidates % | first 200 n")
for k in range(4): print(k, round(cm.get(k,0),1), int(rm.get(k,0)))
print("mean missing pairs: candidates",round(sum(k*v for k,v in cm.items())/100,2),"first 200",round(np.mean([nmiss(a,b,x) for a,b,x in zip(r.site_A,r.site_B,r.X)]),2))
rnd=np.random.default_rng(0); idx=rnd.choice(len(cand),(2000,200)); arr=np.array([nmiss(*k) for k in cand])
print("random 200: mean of means",round(arr[idx].mean(),2),"95% range",np.round(np.quantile(arr[idx].mean(1),[.025,.975]),2), "share with 3:",np.round(np.quantile((arr[idx]==3).mean(1),[.025,.975]),3))
