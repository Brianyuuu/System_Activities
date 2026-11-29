import sys, json, numpy as np
from pathlib import Path
PROJECT=Path("/vast/projects/mtranc/wharton"); REFILL_DIR=PROJECT/"matrix_refill_20261116"; W=PROJECT/"uniq_dist_20261123"
sys.path[:0]=[str(REFILL_DIR)]
import openpyxl, refill as R
R.np=np; R.openpyxl=openpyxl; R.ROOT=W/"out"
labels=json.load(open(W/"out/labels.json")); wanted=set(labels)
found={}
for name in (REFILL_DIR/"resolved_vectors_verified_batch.npz",PROJECT/"matrix_refill_20261113/resolved_vectors_verified_batch.npz",PROJECT/"matrix_refill_20261113/resolved_vectors.npz",PROJECT/"matrix_merge_v4_20261117/embed/cache/gemini"):
    if name.suffix!=".npz" or not name.is_file(): continue
    with np.load(name,allow_pickle=False) as z:
        for t,v in zip(z["texts"].tolist(),z["vectors"],strict=True):
            if t in wanted and t not in found: found[t]=v
    print("npz",name.name,len(found),len(wanted),flush=True)
if wanted-found.keys():
    extra,_=R.cache_lookup(wanted-found.keys()); found.update(extra)
    print("after cache_lookup",len(found),len(wanted),flush=True)
for f in sorted((PROJECT/"matrix_merge_v4_20261117/embed/cache/gemini").glob("*.npz")):
    with np.load(f,allow_pickle=False) as z:
        for t,v in zip(z["texts"].tolist(),z["vectors"],strict=True):
            if t in wanted and t not in found: found[t]=v
print("after v4 embed cache",len(found),len(wanted),flush=True)
miss=sorted(wanted-found.keys()); print("MISSING",len(miss),miss[:20],flush=True)
if miss:
    json.dump(miss,open(W/"out/missing_labels.json","w")); sys.exit(2)
V=np.stack([np.asarray(found[l],dtype=np.float32) for l in labels])
assert V.shape[1]==3072 and np.isfinite(V).all() and (np.linalg.norm(V,axis=1)>1e-12).all()
np.save(W/"out/label_vectors.npy",V); print("saved",V.shape)
