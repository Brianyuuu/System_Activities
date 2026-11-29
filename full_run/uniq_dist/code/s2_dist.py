import numpy as np, pandas as pd, json, scipy.sparse as sp
W="/vast/projects/mtranc/wharton/uniq_dist_20261123/out"
h=pd.read_parquet(f"{W}/hits.parquet"); meta=pd.read_parquet(f"{W}/meta.parquet")
labels=json.load(open(f"{W}/labels.json")); lid={l:i for i,l in enumerate(labels)}
V=np.load(f"{W}/label_vectors.npy").astype(np.float64); V/=np.linalg.norm(V,axis=1,keepdims=True)
# firm-year index
fy=h[["company_id","year"]].drop_duplicates().reset_index(drop=True)
fy["row"]=np.arange(len(fy))
h=h.merge(fy,on=["company_id","year"]); h["col"]=h.label_norm.map(lid)
N=len(fy); P=len(labels)
B=sp.csr_matrix((np.ones(len(h)),(h.row,h.col)),shape=(N,P))
df=np.asarray(B.sum(0)).ravel(); active=df>0
idf=1+np.log((N+1)/(df+1))
mu=V[active].mean(0); C=V-mu          # centered, not re-normalized
print("N firm-years",N,"active labels",int(active.sum()),flush=True)
fy=fy.merge(meta.drop_duplicates(["company_id","year"]),on=["company_id","year"],how="left")
fy["icb_new"]=fy.icb_new.fillna("").astype(str)
Xe=sp.diags(np.sqrt(idf))@B.T; Xe=(sp.csr_matrix(B)@sp.diags(np.sqrt(idf)))
Se=np.asarray(Xe@C); Se/=np.linalg.norm(Se,axis=1,keepdims=True)
Xt=sp.csr_matrix(B@sp.diags(idf)); nr=np.sqrt(np.asarray(Xt.multiply(Xt).sum(1)).ravel()); Xt=sp.diags(1/nr)@Xt
def run(M,sparse,year_rows,inds):
    G=M[year_rows]; S=G@G.T; S=S.toarray() if sparse else S
    S=np.clip(S,-1,1); n=len(year_rows); np.fill_diagonal(S,-np.inf)
    j=S.argmax(1); d1=1-S[np.arange(n),j]
    dind=np.full(n,np.nan); nind=np.zeros(n,int)
    for ind in np.unique(inds):
        idx=np.where(inds==ind)[0]; nind[idx]=len(idx)-1
        if len(idx)<2 or ind=="": continue
        Gi=G[idx]; s=np.asarray(Gi.sum(0)).ravel() if sparse else Gi.sum(0)
        dot=np.asarray(Gi@s).ravel(); num=dot-1; den2=float(s@s)-2*dot+1
        ok=den2>1e-12; c=np.where(ok,num/np.sqrt(np.where(ok,den2,1)),np.nan)
        dind[idx]=1-np.clip(c,-1,1)
    return d1,j,dind
outs={}
for name,M,sparse in (("embedding",Se,False),("tfidf",Xt,True)):
    rows=[]
    for yr,g in fy.groupby("year"):
        r=g.row.values; inds=g.icb_new.values
        if len(r)<2:
            d1=np.full(len(r),np.nan); j=np.zeros(len(r),int); dind=np.full(len(r),np.nan); nind=np.zeros(len(r),int)
        else: d1,j,dind=run(M,sparse,r,inds); nind=pd.Series(inds).map(pd.Series(inds).value_counts()).values-1
        o=pd.DataFrame({"company_id":g.company_id.values,"year":yr,"icb_new":g.icb_new.values,"ticker":g.company_ticker.values,
           "dist_closest":d1,"closest_id":g.company_id.values[j] if len(r)>1 else None,
           "closest_ticker":g.company_ticker.values[j] if len(r)>1 else None,"dist_industry":dind,"n_industry_peers":nind})
        rows.append(o); print(name,yr,len(r),flush=True)
    o=pd.concat(rows).sort_values(["company_id","year"]); o.to_csv(f"{W}/firm_year_distance_{name}.csv",index=False)
    print(name,o.describe().to_string(),flush=True)
