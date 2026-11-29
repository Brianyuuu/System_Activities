"""Shared pipeline: clean an Item 1 md (deletion-only, offset-preserving), locate mapped sentences,
assign subsections, and build rule-B segments / groups for any distance threshold."""
import re, bisect, itertools, numpy as np, pandas as pd, networkx as nx
ROOT='/Users/brian/Dropbox/Wharton/SystemAct/full_run/fit/full_mapping/'
FIRMS={'LUV':'0000092380-16-000175','LUV2005':'0000950134-06-001553','LUV2015':'0000092380-16-000175','LUV2025':'0000092380-26-000004','DAL':'0000027904-16-000018','DIS':'0001001039-15-000255','NFLX':'0001065280-16-000047'}
TERM=re.compile(r'[.!?:;]["”’)]*$')
NUM=re.compile(r'[\$\(\)%\d.,\s-]+')
STOP={'of','the','a','an','and','or','to','which','as','in','for','with','by','at','on','that','from','its','our'}
MARK={'®','SM','TM','SM.','TM.','™'}

def lines(tk):
    t=open(ROOT+f'raw_text_mapping/src/{FIRMS[tk]}_item1.md').read()
    t=t.split('\n---\n',1)[1] if t.startswith('---') else t
    return [l.strip() for l in t.split('\n')]

def first(L,s,start=0): return next(i for i in range(start,len(L)) if L[i]==s)
def tables(tk,L):
    """table line ranges (inclusive), identified by their header and last cell; prose footnotes kept."""
    R=[]
    if tk=='LUV2005':
        a=first(L,'Average Cost'); R+=[(a-1,first(L,'%',first(L,'1,342',a)))]
        R+=[(first(L,'Employee Group'),first(L,'December 2012',first(L,'Employee Group')))]
    if tk=='LUV2025':
        a=first(L,'Year ended December 31,'); R+=[(a,first(L,'Average trip duration (hours)',a)+3)]
        a=first(L,'Year',first(L,'Fuel and Fleet')); R+=[(a,first(L,'%',first(L,'Fourth Quarter 2025',a)))]
        a=first(L,'Year ended December 31,',a); R+=[(a,first(L,'79.2',a))]
        a=first(L,'Year ended December 31,',a+1); R+=[(a,first(L,'10.9',a))]
        a=first(L,'Employee Group'); R+=[(a,first(L,'Amendable May 2028',first(L,'Southwest Meteorologists',a)))]
    if tk in ('LUV','LUV2015'):
        R+=[(first(L,'Year'),first(L,'%',first(L,'Fourth Quarter 2015')))]
        a=first(L,'Year ended December 31,'); R+=[(a,first(L,'68.3',a))]
        R+=[(first(L,'Employee Group'),first(L,'In negotiations',first(L,'Southwest Source of Support Representatives')))]
    if tk=='DAL':
        a=first(L,'Year'); R+=[(a,first(L,'%',first(L,'2013',a)))]
        b=a; R+=[(first(L,'(1)',b+1),first(L,'(1)',b+1))]                     # lone footnote markers under fuel table
        R+=[(first(L,'(2)',a),first(L,'(2)',a))]
        a=first(L,'Employee Group'); R+=[(a,first(L,'(1)',first(L,'Endeavor Air Dispatchers',a)))]
    if tk=='DIS':
        a=first(L,'Estimated'); R+=[(a,first(L,'(1)',first(L,'FYI',a)))]
        a=first(L,'TV Station'); R+=[(a,first(L,'(1)',first(L,'KFSN',a)))]
    return set(i for a,b in R for i in range(a,b+1))

def pages(L,TAB):
    toc=[i for i,l in enumerate(L) if l.lower()=='table of contents']
    P=set()
    for i in toc:
        P.add(i)
        if i>0 and re.fullmatch(r'\d{1,3}',L[i-1]): P.add(i-1)
    if not toc:                                   # no running header: longest +1 chain of standalone numbers
        cand=[(i,int(l)) for i,l in enumerate(L) if i not in TAB and re.fullmatch(r'\d{1,2}',l)]
        best=[]
        for k,(i,v) in enumerate(cand):
            chain=[i];want=v+1
            for j,w in cand[k+1:]:
                if w==want: chain.append(j); want+=1
            if len(chain)>len(best): best=chain
        if len(best)>=3: P|=set(best)
    return P

def clean(tk):
    L=lines(tk); TAB=tables(tk,L); PG=pages(L,TAB)
    NL=[(i,l) for i,l in enumerate(L) if l]
    T0=' '.join(l for _,l in NL)
    keep=[]
    for k,(i,l) in enumerate(NL):
        drop=i in TAB or i in PG or l in MARK
        kl=[not drop]*len(l)
        if l in ('SM.','TM.'): kl=[False,False,True]
        keep+=kl
        if k<len(NL)-1:
            j,nxt=NL[k+1]
            glue=bool(re.match(r'[,.;:)”’%]',nxt)) or nxt in ('SM.','TM.') or (l[-1:].isdigit() and bool(re.match(r'(st|nd|rd|th)\b',nxt)))
            keep.append(not drop and not glue)
    keep=np.array(keep); assert len(keep)==len(T0)
    C=''.join(c for c,k in zip(T0,keep) if k)
    m=np.cumsum(keep)-1
    C2=[];m2=np.zeros(len(C),int);j=-1
    for t,c in enumerate(C):
        if c==' ' and (not C2 or C2[-1]==' '): m2[t]=max(j,0); continue
        C2.append(c); j+=1; m2[t]=j
    C2=''.join(C2)
    f=lambda o: int(m2[max(m[min(o,len(T0)-1)],0)])
    # line start offsets in T0
    off=[];p=0
    for i,l in NL: off.append(p); p+=len(l)+1
    return dict(tk=tk,L=L,NL=NL,T0=T0,C=C2,keep=keep,f=f,TAB=TAB,PG=PG,line_off=off)

def headings(D):
    """short title lines: not noise, <=12 words, no sentence-final/comma punctuation, previous real line closed,
    next real line starts a new sentence (uppercase / dash / bullet)."""
    L,TAB,PG=D['L'],D['TAB'],D['PG']
    real=[i for i,l in enumerate(L) if l and i not in TAB and i not in PG and l not in MARK]
    H={}
    for k,i in enumerate(real):
        l=L[i]; prv=L[real[k-1]] if k else '.'; nxt=L[real[k+1]] if k+1<len(real) else 'X'
        if l.startswith('#'): H[i]=l.lstrip('# '); continue
        if len(l.split())<=12 and not re.search(r'[.!?:;,]["”’)]*$',l) and re.match(r'[A-Z0-9“"]',l) \
           and (TERM.search(prv) or real[k-1] in H or prv.startswith('#')) and re.match(r'[A-Z“"(•▪—–-]',nxt) \
           and not l.startswith('•') and l.split()[-1].lower() not in STOP:
            H[i]=l
    tk=D.get('tk','')
    if tk.startswith('LUV2'):      # LUV multi-year docs: wrapped paragraphs -> keep title-case headings only
        tc=lambda h:re.search('[A-Za-z]',h) and all(w[0].isupper() for w in re.findall(r"[A-Za-z][A-Za-z’'.-]*",h) if len(w)>3)
        H={i:h for i,h in H.items() if tc(h) or L[i].startswith('#')}
    if tk=='LUV2005':              # 2005 run-in headings under Regulation / Marketing
        for k,i in enumerate(real):
            if L[i] in ('Economic.','Safety.','Security.','Environmental.','Customer Service Commitment.') and (TERM.search(L[real[k-1]]) or real[k-1] in H): H[i]=L[i].rstrip('.')
    return H

def locate(D,M):
    """sentence spans in T0 and cleaned text; section = nearest preceding heading line."""
    T0=D['T0']; norm=lambda s:re.sub(r'\s+',' ',str(s)).strip()
    S=M.drop_duplicates('original_sentence')[['original_sentence']].copy()
    S['o_start']=[T0.find(norm(s)) for s in S.original_sentence]
    S['n_occ']=[T0.count(norm(s)) for s in S.original_sentence]
    assert (S.o_start>=0).all()
    S['o_end']=S.o_start+[len(norm(s)) for s in S.original_sentence]
    S=S.sort_values(['o_start','o_end']).reset_index(drop=True); S['sentence_no']=np.arange(1,len(S)+1)
    keep,f=D['keep'],D['f']
    sp=[]
    for a,b in zip(S.o_start,S.o_end):
        idx=np.nonzero(keep[a:b])[0]; sp.append((f(a+idx[0]),f(a+idx[-1])+1) if len(idx) else (f(a),f(a)))
    S['c_start']=[x[0] for x in sp]; S['c_end']=[x[1] for x in sp]
    S['noise_chars']=[int((~keep[a:b]).sum()) for a,b in zip(S.o_start,S.o_end)]
    H=headings(D); hl=sorted(H); off=D['line_off']; nl=[i for i,_ in D['NL']]
    hoff=[off[nl.index(i)] for i in hl]
    mid=(S.o_start+S.o_end)//2
    S['section_line']=[hl[bisect.bisect_right(hoff,o)-1] if bisect.bisect_right(hoff,o) else -1 for o in mid]
    S['section']=[H.get(i,'(top)') for i in S.section_line]
    # sentence units (sentence ends + bullets) on raw and clean text
    def bnds(X): return sorted(set([0]+[m.end() for m in re.finditer(r'(?<=[.!?;])["”’)]*\s+(?=[A-Z“"•▪(])',X)]+[m.start() for m in re.finditer('[•▪]',X)]))
    b0,bc=bnds(T0),bnds(D['C'])
    S['o_real']=S.o_start.map(lambda o:bisect.bisect_right(b0,o)); S['c_real']=S.c_start.map(lambda o:bisect.bisect_right(bc,o))
    # word offsets in clean text
    C=D['C']; wpos=[m.start() for m in re.finditer(r'\S+',C)]
    S['c_wstart']=S.c_start.map(lambda o:bisect.bisect_left(wpos,o)); S['c_wend']=S.c_end.map(lambda o:bisect.bisect_left(wpos,o))
    wpos0=[m.start() for m in re.finditer(r'\S+',T0)]
    S['o_wstart']=S.o_start.map(lambda o:bisect.bisect_left(wpos0,o)); S['o_wend']=S.o_end.map(lambda o:bisect.bisect_left(wpos0,o))
    return S,H,len(b0),len(bc)

def pair_gaps(S,ver='c'):
    a=S[f'{ver}_wstart'].values; b=S[f'{ver}_wend'].values; ca=S[f'{ver}_start'].values; cb=S[f'{ver}_end'].values
    n=len(S); I,J=np.triu_indices(n,1)
    gw=np.maximum(0,np.maximum(a[I],a[J])-np.minimum(b[I],b[J]))
    gc=np.maximum(0,np.maximum(ca[I],ca[J])-np.minimum(cb[I],cb[J]))
    same=(S.section_line.values[I]==S.section_line.values[J])
    ds=np.abs(S[f'{ver}_real'].values[I]-S[f'{ver}_real'].values[J])
    return pd.DataFrame(dict(i=I,j=J,gap_words=gw,gap_chars=gc,same_sec=same,dsent=ds))

def segments(S,P,wthr=None,cthr=None,k=3):
    near=np.zeros(len(P),bool)
    if wthr is not None: near|=P.gap_words.values<=wthr
    if cthr is not None: near|=P.gap_chars.values<=cthr
    if k is not None and k>=0: near|=(P.same_sec.values&(P.dsent.values<=k))
    G=nx.Graph(); G.add_nodes_from(range(len(S))); G.add_edges_from(zip(P.i.values[near],P.j.values[near]))
    comp=sorted(nx.connected_components(G),key=min)
    seg=np.zeros(len(S),int)
    for s,c in enumerate(comp,1): seg[list(c)]=s
    return seg

def groups(M,seg_of_sent,spec):
    """parents in >1 segment: specific ones keep one node (bridge); others split per segment."""
    sg=M.sentence_no.map(dict(zip(range(1,len(seg_of_sent)+1),seg_of_sent)))
    node=[p if p in spec else f'{p}@{g}' for p,g in zip(M.parent_label,sg)]
    G=nx.Graph()
    for g,x in pd.DataFrame({'s':sg.values,'n':node}).groupby('s'):
        ns=sorted(set(x.n)); G.add_nodes_from(ns); G.add_edges_from(zip(ns,ns[1:]))
    comps=sorted(nx.connected_components(G),key=lambda c:min(sg[pd.Series(node).isin(c).values]))
    gid={n:i+1 for i,c in enumerate(comps) for n in c}
    return sg.values,np.array(node),np.array([gid[n] for n in node]),len(comps)

def DATA(tk):
    """per-firm input folder: LUV multi-year runs live under luv_compare/data/."""
    return ROOT+(f'luv_compare/data/{tk}/' if tk.startswith('LUV2') else f'raw_text_mapping/{tk}/')

# ---------- word gaps that skip numbers and place names (used by the 100-word rule) ----------
GEO_STOP={'Airport','Wright','Aloha','Mission','Wayne','Republic','Central','Alliance','Union','Mobile','Monroe','Anderson',
          'Independence','Whitney','Vista','Liberty','Sunset','Paradise','Golden','Winchester','Sunrise','University of Texas','University','Jackson',
          'Delta','Disney','Netflix','Southwest','Commerce','Enterprise','Pleasant','Fairfield','Franklin','Lincoln'}
_GEO=None
def geo_pattern():
    """US cities (GeoNames, pop >= 15,000, via geonamescache) + US states + countries (pycountry), minus GEO_STOP (words/brands)."""
    global _GEO
    if _GEO is None:
        import geonamescache, pycountry
        names={v['name'] for v in geonamescache.GeonamesCache().get_cities().values() if v['countrycode']=='US'}|{'New York'}
        names|={s.name for s in pycountry.subdivisions.get(country_code='US')}
        for c in pycountry.countries: names|={c.name}|({getattr(c,'common_name','')}-{''})
        names-=GEO_STOP
        _GEO=re.compile(r'(?<![A-Za-z])('+'|'.join(sorted(map(re.escape,names),key=len,reverse=True))+r')(?![A-Za-z])')
    return _GEO

def drop_tokens(C):
    """bool per whitespace token of C: True = not counted (contains a digit, or lies inside a place-name match)."""
    toks=[(m.start(),m.end(),m.group()) for m in re.finditer(r'\S+',C)]
    spans=[(m.start(),m.end()) for m in geo_pattern().finditer(C)]; st=[a for a,_ in spans]
    out=np.zeros(len(toks),bool)
    for k,(a,b,t) in enumerate(toks):
        if re.search(r'\d',t): out[k]=True; continue
        i=bisect.bisect_right(st,a)-1
        if i>=0 and a<spans[i][1]: out[k]=True
    return out

def filtered_word_pos(S,C):
    """copy of S whose c_wstart/c_wend count only kept tokens, so pair_gaps() gives gaps without numbers/place names."""
    keep=~drop_tokens(C); cum=np.concatenate([[0],np.cumsum(keep)])
    S2=S.copy(); S2['c_wstart']=cum[S.c_wstart.values]; S2['c_wend']=cum[S.c_wend.values]
    return S2
