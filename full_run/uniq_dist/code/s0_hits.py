import pyarrow.parquet as pq, pandas as pd, unicodedata, re, json
W="/vast/projects/mtranc/wharton/uniq_dist_20261123"
P="/vast/projects/mtranc/wharton/gemini_pairs/global/gemini_audited_pairs_refill_v4merge_20261117.parquet"
t=pq.read_table(P,columns=["parent_label","company_id","company_ticker","year","icb_new"]).to_pandas()
print("rows",len(t),flush=True)
t=t.drop_duplicates()
print("distinct rows",len(t),flush=True)
def norm(s): return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s)).strip().casefold()
t["label_norm"]=t.parent_label.map(norm)
meta=t[["company_id","year","company_ticker","icb_new"]].drop_duplicates()
d=meta.groupby(["company_id","year"]).size()
print("firm-years",len(d),"with >1 meta rows",(d>1).sum(),flush=True)
print(meta[meta.set_index(["company_id","year"]).index.isin(d[d>1].index)].sort_values(["company_id","year"]).head(20).to_string(),flush=True)
print("null icb",t.icb_new.isna().sum(),"null ticker",t.company_ticker.isna().sum())
h=t[["company_id","year","label_norm"]].drop_duplicates()
print("hits",len(h),"labels",h.label_norm.nunique(),"years",h.year.min(),h.year.max(),flush=True)
h.to_parquet(f"{W}/out/hits.parquet"); meta.to_parquet(f"{W}/out/meta.parquet")
json.dump(sorted(h.label_norm.unique()),open(f"{W}/out/labels.json","w"))
