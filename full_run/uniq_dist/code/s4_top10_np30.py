# Top-10 peer distance (embedding) recomputed within firms whose EVERY firm-year has n_parent > MINP.
# Firm-year vectors (idf, centering) are identical to s3_top10.py (built on the full sample);
# only the candidate peer set is restricted.
import numpy as np, pandas as pd, json, scipy.sparse as sp
W="/vast/projects/mtranc/wharton/uniq_dist_20261123/out"; MINP=30; K=10
h=pd.read_parquet(f"{W}/hits.parquet"); meta=pd.read_parquet(f"{W}/meta.parquet")
labels=json.load(open(f"{W}/labels.json")); lid={l:i for i,l in enumerate(labels)}
V=np.load(f"{W}/label_vectors.npy").astype(np.float64); V/=np.linalg.norm(V,axis=1,keepdims=True)
fy=h[["company_id","year"]].drop_duplicates().reset_index(drop=True); fy["row"]=np.arange(len(fy))
h=h.merge(fy,on=["company_id","year"]); h["col"]=h.label_norm.map(lid)
N=len(fy); P=len(labels)
B=sp.csr_matrix((np.ones(len(h)),(h.row,h.col)),shape=(N,P))
df=np.asarray(B.sum(0)).ravel(); active=df>0; idf=1+np.log((N+1)/(df+1))
mu=V[active].mean(0); C=V-mu
fy=fy.merge(meta.drop_duplicates(["company_id","year"]),on=["company_id","year"],how="left")
fy["icb_new"]=fy.icb_new.fillna("").astype(str)
fy["n_parent_hits"]=np.asarray(B.sum(1)).ravel().astype(int)
Xe=sp.csr_matrix(B)@sp.diags(np.sqrt(idf)); Se=np.asarray(Xe@C); Se/=np.linalg.norm(Se,axis=1,keepdims=True)
fmin=fy.groupby("company_id").n_parent_hits.min()
keep=fmin[fmin>MINP].index
print("firms",fmin.size,"kept",len(keep),"| firm-years",N,"kept",fy.company_id.isin(keep).sum(),flush=True)
fy=fy[fy.company_id.isin(keep)]
rows=[]
for yr,g in fy.groupby("year"):
    r=g.row.values; n=len(r); cid=g.company_id.values; tk=g.company_ticker.values
    o=pd.DataFrame({"company_id":cid,"year":yr,"icb_new":g.icb_new.values,"ticker":tk,"n_parent_hits":g.n_parent_hits.values})
    k=min(K,n-1)
    if k>=1:
        G=Se[r]; S=np.clip(G@G.T,-1,1); np.fill_diagonal(S,-np.inf)
        order=np.argsort(-S,axis=1,kind="stable")[:,:k]; dist=1-np.take_along_axis(S,order,axis=1)
    o["dist_closest_np30"]=dist[:,0] if k>=1 else np.nan
    o["dist_top10_np30"]=dist[:,:10].mean(1) if k>=10 else np.nan
    o["n_peers_year_np30"]=n-1
    for j in range(K): o[f"closest_ticker_{j+1}"]=tk[order[:,j]] if j<k else None
    for j in range(K): o[f"closest_id_{j+1}"]=cid[order[:,j]] if j<k else None
    rows.append(o); print(yr,n,flush=True)
o=pd.concat(rows).sort_values(["company_id","year"])
o.to_csv(f"{W}/firm_year_distance_top10_embedding_np30.csv",index=False)
print(o[["dist_closest_np30","dist_top10_np30","n_peers_year_np30","n_parent_hits"]].describe().to_string(),flush=True)
