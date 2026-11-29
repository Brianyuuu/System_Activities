"""LUV 2005 / 2015 / 2025: phrase->sentence->parent map, cleaned text, sentence table (inputs for build_groups)."""
import sys, os
sys.path.insert(0,os.path.dirname(__file__)); from core import *
import build_map
for tk in sys.argv[1:] or ['LUV2005','LUV2015','LUV2025']:
    A=build_map.build(tk)
    nf=(~A.found).sum()
    if nf: print(f'   dropping {nf} rows whose sentence is not in this Item 1:', A.loc[~A.found,'original_sentence'].str[:80].unique()[:5])
    A=A[A.found].drop(columns='found'); out=DATA(tk); os.makedirs(out,exist_ok=True)
    A.to_csv(out+'pairs_with_original_sentences.csv',index=False)
    D=clean(tk); S,H,n0,nc=locate(D,A)
    M=A.merge(S[['original_sentence','sentence_no']],on='original_sentence')
    open(out+'item1_clean.txt','w').write(D['C']); S.to_csv(out+'sentences.csv',index=False); M.to_csv(out+'_map_with_sentence_no.csv',index=False)
    print(f'   {tk}: words {len(D["C"].split())}, headings {len(H)}, mapped sentences {len(S)}, parents {M.parent_label.nunique()}, rows {len(M)}')
