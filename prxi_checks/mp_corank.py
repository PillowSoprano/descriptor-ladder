import sys, numpy as np, pandas as pd
mp=pd.read_csv(sys.argv[1]); c=mp[["A","B","X"]].drop_duplicates().reset_index(drop=True)
A=sorted(c.A.unique());B=sorted(c.B.unique());X=sorted(c.X.unique())
a=c.A.map({k:i for i,k in enumerate(A)}).to_numpy();b=c.B.map({k:i for i,k in enumerate(B)}).to_numpy();x=c.X.map({k:i for i,k in enumerate(X)}).to_numpy()
def design(blocks):
    cols=[];off=0;n=len(c)
    sizes={"A":len(A),"B":len(B),"X":len(X),"AB":len(A)*len(B),"AX":len(A)*len(X),"BX":len(B)*len(X)}
    idx={"A":a,"B":b,"X":x,"AB":a*len(B)+b,"AX":a*len(X)+x,"BX":b*len(X)+x}
    Z=np.zeros((n,1+sum(sizes[k] for k in blocks)));Z[:,0]=1;off=1
    for k in blocks: Z[np.arange(n),off+idx[k]]=1; off+=sizes[k]
    return Z
for name,bl in (("additive",["A","B","X"]),("pair",["A","B","X","AB","AX","BX"])):
    Z=design(bl); r=np.linalg.matrix_rank(Z); print(name,"n",len(c),"rank",r,"corank",len(c)-r)
# oxides only, two-site with AB
o=c[c.X=="O"]; print("oxides",len(o),"distinct AB",o[["A","B"]].drop_duplicates().shape[0])
