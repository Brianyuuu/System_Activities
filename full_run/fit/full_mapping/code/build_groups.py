"""Run: python build_groups.py LUV DAL [--sonnet | --union | --sonnet3]
Final rule for every firm: cleaned text, gap <=45 words OR (same subsection AND <=3 sentences apart);
specific bridge = multi-segment parent used by <15% of all 2,494 firms; general parents split per segment."""
import sys, os, itertools, json
sys.path.insert(0,os.path.dirname(__file__)); from core import *
WTHR,K,SPEC_SHARE=45,3,0.15
W100='--w100' in sys.argv           # alt rule: gap <=100 words (numbers & place names not counted), no subsection rule
if W100: WTHR,K=100,-1
SFX='_w100' if W100 else ''
# parent_breadth.csv (firm_share; breadth judge) is archived; only the archived breadth/union judges need it.
_bp=ROOT+'archive/parent_breadth.csv'
br=pd.read_csv(_bp,index_col=0) if os.path.exists(_bp) else pd.DataFrame({'firm_share':pd.Series(dtype=float)})
TOP={'DIS':['MEDIA NETWORKS','PARKS AND RESORTS','STUDIO ENTERTAINMENT','CONSUMER PRODUCTS','INTERACTIVE','INTELLECTUAL PROPERTY PROTECTION','AVAILABLE INFORMATION']}

def run(tk,judge='breadth'):
    """judge='breadth': specific = firm_share<0.15;  judge='sonnet': specific = Sonnet judges the firm's text under this bridge as strategic (sonnet_judge/sonnet_strategy_labels.csv);
    judge='union': specific if EITHER breadth (<15% of firms) OR Sonnet (strategic)."""
    D=clean(tk); S=pd.read_csv(DATA(tk)+'sentences.csv'); M=pd.read_csv(DATA(tk)+'_map_with_sentence_no.csv')
    P=pair_gaps(filtered_word_pos(S,D['C']) if W100 else S,'c'); seg=segments(S,P,wthr=WTHR,k=K)
    S['segment']=seg; M['segment']=M.sentence_no.map(dict(zip(S.sentence_no,seg)))
    # top-level section (DIS: reporting segment)
    H=headings(D)
    if tk in TOP:
        tl=sorted(i for i,h in H.items() if h in TOP[tk])
        S['top_section']=[H[max([c for c in tl if c<=l] or [tl[0]])] for l in S.section_line]
    else: S['top_section']=''
    M['top_section']=M.sentence_no.map(dict(zip(S.sentence_no,S.top_section)))
    nseg=M.groupby('parent_label').segment.nunique(); bridges=list(nseg[nseg>1].index)
    sb={p for p in bridges if br.firm_share.get(p,0)<SPEC_SHARE}
    if judge in ('sonnet','union'):
        if os.path.exists(ROOT+'sonnet_judge/sonnet_strategy_labels.csv'):
            J=pd.read_csv(ROOT+'sonnet_judge/sonnet_strategy_labels.csv'); J=J[J.firm==tk].set_index('parent_label').sonnet_kind
        else:                                                # original file gone: same Sonnet 2.0 labels kept as column s2 here
            J=pd.read_csv(ROOT+'sonnet_judge_v3/compare_union_vs_sonnet3.csv'); J=J[J.firm==tk].set_index('parent_label').s2.map({'specific':'strategic','general':'non-strategic'})
        assert set(bridges)<=set(J.index), set(bridges)-set(J.index)
        ss={p for p in bridges if J[p]=='strategic'}          # Sonnet: firm's text carries strategy information
    if judge=='sonnet3':                                       # Sonnet 3.0: label GENERAL vs SPECIFIC (user prompt)
        J3=pd.read_csv(ROOT+'sonnet_judge_v3/sonnet3_labels.csv'); J3=J3[J3.firm.str.extract(r'\((\w+)\)')[0]==tk].set_index('parent_label').label
        assert set(bridges)<=set(J3.index), set(bridges)-set(J3.index)
        spec={p for p in bridges if J3[p].upper()=='SPECIFIC'}
    elif judge in ('gv4','gs2'):                              # Gemini 3.8 Flash: v4 label prompt / Sonnet-2.0 strategy prompt
        JG=pd.read_csv(ROOT+f'luv_compare/gemini/{judge}_labels.csv'); JG=JG[JG.firm==tk].set_index('parent_label').specific
        assert set(bridges)<=set(JG.index), set(bridges)-set(JG.index)
        spec={p for p in bridges if JG[p]==1}
    elif judge in ('v2','v4'):                               # Gemini 3.8 Flash on the 100-word-rule bridges: v2 = Sonnet-2.0 prompt, v4 = v4 prompt
        JG=pd.read_csv(ROOT+f'{judge}_w100/labels.csv'); JG=JG[JG.firm==tk].set_index('parent_label').specific
        assert set(bridges)<=set(JG.index), set(bridges)-set(JG.index)
        spec={p for p in bridges if JG[p]==1}
    elif judge=='manual':                                      # user's hand labels (1 = specific)
        JM=pd.read_csv(ROOT+'manual_judge/manual_labels.csv'); JM=JM[JM.firm==tk].set_index('parent_label').specific
        assert set(bridges)<=set(JM.index), set(bridges)-set(JM.index)
        spec={p for p in bridges if JM[p]==1}
    else: spec=sb if judge=='breadth' else ss if judge=='sonnet' else sb|ss
    sg,node,gid,n=groups(M,seg,spec); M['node']=node; M['group']=gid
    M['firm_share']=M.parent_label.map(br.firm_share)
    # sentence links under the rule
    near=(P.gap_words<=WTHR)|((K>=0)&P.same_sec&(P.dsent<=K))
    L=P[near][['i','j','gap_words','gap_chars','same_sec','dsent']].copy(); L['s_i']=S.sentence_no.values[L.i]; L['s_j']=S.sentence_no.values[L.j]
    # tables
    B=pd.DataFrame({'parent_label':bridges})
    B['firm_share']=B.parent_label.map(br.firm_share); B['kind']=np.where(B.parent_label.isin(spec),'specific','general')
    B['n_segments']=B.parent_label.map(nseg); B['segments']=B.parent_label.map(M.groupby('parent_label').segment.agg(lambda x:','.join(map(str,sorted(set(x))))))
    B['groups']=B.parent_label.map(M.groupby('parent_label').group.agg(lambda x:','.join(map(str,sorted(set(x))))))
    B=B.sort_values(['kind','n_segments'],ascending=[False,False])
    segtab=S.groupby('segment').agg(sentences=('sentence_no',lambda x:','.join(map(str,x))),headings=('section',lambda x:' / '.join(dict.fromkeys(x))),
                                     top_section=('top_section','first'),start_word=('c_wstart','min'),end_word=('c_wend','max'))
    segtab['group']=segtab.index.map(M.groupby('segment').group.first())
    segtab['n_parents']=segtab.index.map(M.groupby('segment').parent_label.nunique())
    gt=M.groupby('group').agg(segments=('segment',lambda x:','.join(map(str,sorted(set(x))))),n_segments=('segment','nunique'),
                              n_sentences=('sentence_no','nunique'),n_parent_nodes=('node','nunique'))
    gt['headings']=[' / '.join(dict.fromkeys(segtab.loc[[int(s) for s in v.split(',')],'headings'].str.split(' / ').sum())) for v in gt.segments]
    gt['specific_bridges']=[ '; '.join(sorted(set(M[(M.group==g)&M.parent_label.isin(spec)].parent_label))) for g in gt.index]
    out=ROOT+f'{judge}_w100/data/{tk}/' if judge in ('v2','v4') else DATA(tk)+judge+SFX+'/' if tk.startswith('LUV2') else ROOT+f'{judge}_version{SFX}/{tk}/' if W100 else ROOT+tk+'/' if judge=='breadth' else ROOT+f'{judge}_version/{tk}/'
    os.makedirs(out,exist_ok=True)
    keep=['sentence_no','original_sentence','phrase','phrase_id','evidence_type','source_year','source_accession','parent_id','parent_label',
          'parent_in_matrix','firm_share','segment','group','node','top_section']
    M=M.merge(S[['sentence_no','section','o_start','o_end','c_start','c_end','c_wstart','c_wend','c_real','noise_chars']],on='sentence_no')
    M[keep+['section','o_start','o_end','c_start','c_end','c_wstart','c_wend','c_real','noise_chars']].sort_values(['sentence_no','parent_label']).to_csv(out+'s_p_P_mapping.csv',index=False)
    S.to_csv(out+'sentences.csv',index=False); segtab.to_csv(out+'segments.csv'); B.to_csv(out+'bridges.csv',index=False); gt.to_csv(out+'groups.csv')
    L.to_csv(out+'sentence_links.csv',index=False)
    return S,M,L,spec,B,gt,segtab

if __name__=='__main__':
    judge=next((a[2:] for a in sys.argv if a in ('--gv4','--gs2','--v2','--v4')),None) or ('manual' if '--manual' in sys.argv else 'sonnet3' if '--sonnet3' in sys.argv else 'sonnet' if '--sonnet' in sys.argv else 'union' if '--union' in sys.argv else 'breadth')
    for tk in [a for a in sys.argv[1:] if not a.startswith('--')]:
        S,M,L,spec,B,gt,segtab=run(tk,judge)
        print(f'===== {tk}: segments {S.segment.max()}  groups {len(gt)}  specific bridges {len(spec)} / {len(B)}')
        for g,r in gt.iterrows():
            print(f'  G{g}: segs {r.segments} | {r.n_sentences} sent, {r.n_parent_nodes} nodes | {r.headings[:150]}')
