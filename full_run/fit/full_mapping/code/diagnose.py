"""Noise impact + threshold sensitivity for each firm (LUV as reference)."""
import sys, os, pandas as pd, numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from core import *
rows=[];noise=[]
for tk in ['LUV','DAL','DIS','NFLX']:
    D=clean(tk); M=pd.read_csv(ROOT+f'raw_text_mapping/maps/{tk}_2015_pairs_with_original_sentences.csv')
    S,H,n0,nc=locate(D,M)
    M=M.merge(S[['original_sentence','sentence_no']],on='original_sentence')
    os.makedirs(DATA(tk),exist_ok=True); open(DATA(tk)+'item1_clean.txt','w').write(D['C'])
    S.to_csv(DATA(tk)+'sentences.csv',index=False); M.to_csv(DATA(tk)+'_map_with_sentence_no.csv',index=False)
    T0,C=D['T0'],D['C']
    noise.append(dict(firm=tk,words_raw=len(T0.split()),words_clean=len(C.split()),chars_raw=len(T0),chars_clean=len(C),
        table_lines=len(D['TAB']),page_footer_lines=len(D['PG']),mark_lines=sum(l in MARK for l in D['L']),headings=len(H),
        sentence_units_raw=n0,sentence_units_clean=nc,mapped_sentences=len(S),mapped_with_noise=int((S.noise_chars>0).sum()),
        noise_chars_in_mapped=int(S.noise_chars.sum()),dup_sentences=int((S.n_occ>1).sum()),parents=M.parent_label.nunique(),
        words_per_mapped_sentence_gap=round(len(C.split())/len(S),1)))
    for ver in ['o','c']:
        P=pair_gaps(S,ver)
        for w in [0,15,25,35,50,75,100,150]:
            for k in [None,1,2,3,5]:
                seg=segments(S,P,wthr=w,k=k)
                rows.append(dict(firm=tk,text='raw' if ver=='o' else 'clean',words=w,k=k if k is not None else 'none',segments=seg.max(),
                                 singleton_segments=int((np.bincount(seg)[1:]==1).sum())))
    if tk!='NFLX':
        P=pair_gaps(S,'c'); cons=P[P.j==P.i+1]
        print(tk,'gap (words) between consecutive mapped sentences: quantiles',cons.gap_words.quantile([.1,.25,.5,.75,.9]).round(0).tolist())
    print(tk,'noisy mapped sentences:'); x=S[S.noise_chars>0]
    for _,r in x.iterrows(): print(f'   s{r.sentence_no} noise {r.noise_chars} chars | {r.original_sentence[:120]}')
N=pd.DataFrame(noise); print(N.T.to_string())
R=pd.DataFrame(rows); R.to_csv(ROOT+'threshold_sensitivity.csv',index=False); N.to_csv(ROOT+'noise_summary.csv',index=False)
for tk in ['LUV','DAL','DIS','NFLX']:
    x=R[R.firm==tk].pivot_table(index=['words'],columns=['text','k'],values='segments')
    print('\n',tk,'segments by word-gap threshold (rows) x sentence window k (cols)'); print(x.to_string())
