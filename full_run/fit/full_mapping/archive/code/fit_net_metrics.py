import pandas as pd, itertools, numpy as np
out=[]; det=[]
for t in ["LUV2005","LUV2015","LUV2025","DAL","DIS","NFLX"]:
    g=pd.read_csv(f"data/{t}/groups.csv"); s=pd.read_csv(f"data/{t}/segments.csv"); b=pd.read_csv(f"data/{t}/bridges.csv")
    sp=b[b.kind=="specific"]
    seg_group=dict(zip(s.segment,s.group))
    # segment-graph density per group: pairs of segments sharing >=1 specific bridge
    edges=set()
    for segs in sp.segments.astype(str):
        L=[int(x) for x in segs.split(",")]
        for a,c in itertools.combinations(sorted(set(L)),2): edges.add((a,c))
    rows=[]
    for _,r in g.iterrows():
        m=r.n_segments; segs=[k for k,v in seg_group.items() if v==r.group]
        e=sum(1 for a,c in edges if a in segs and c in segs)
        dens=e/(m*(m-1)/2) if m>=2 else np.nan
        rows.append((r.group,m,r.n_sentences,r.n_parent_nodes,e,dens))
    d=pd.DataFrame(rows,columns=["group","n_seg","n_sent","n_node","edges","density"])
    G=len(d)
    def hhi(x): p=x/x.sum(); h=(p**2).sum(); return h,(h-1/G)/(1-1/G) if G>1 else 1.0, 1/h
    hs,nhs,effs=hhi(d.n_sent.astype(float)); hn,nhn,effn=hhi(d.n_node.astype(float))
    multi=d[d.n_seg>=2]; w=multi.n_sent/multi.n_sent.sum()
    wf_multi=(w*multi.density).sum() if len(multi) else np.nan
    wf_all=(d.n_sent/d.n_sent.sum()*d.density.fillna(1.0)).sum()   # island = 1
    out.append(dict(firm_year=t,segments=len(s),groups=G,largest_sent_share=d.n_sent.max()/d.n_sent.sum(),
        island_sent_share=d[d.n_seg==1].n_sent.sum()/d.n_sent.sum(),
        HHI_sent=hs,NHHI_sent=nhs,effN_sent=effs,HHI_node=hn,NHHI_node=nhn,effN_node=effn,
        within_fit_noIsland=wf_multi,within_fit_islandAs1=wf_all))
    d.insert(0,"firm_year",t); det.append(d)
o=pd.DataFrame(out); pd.set_option("display.width",250)
print(o.round(3).to_string(index=False)); o.to_csv("/private/tmp/claude-501/-Users-brian-Dropbox-Wharton-SystemAct/565ffc62-8a35-43ff-bd18-18df6c22cb7b/scratchpad/fit_net_metrics.csv",index=False)
print(pd.concat(det).query("n_seg>=2").round(3).to_string(index=False))
