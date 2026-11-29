"""Static parent co-location network per firm.  Run: python plot.py LUV DAL DIS NFLX [--sonnet | --union]
Structure comes only from sentence proximity + bridges:
  node  = parent (general bridges split into one node per segment; specific bridges stay one node)
  edge  = same sentence (w=2) or linked sentences (w=1), summed
  group = connected component (segments joined by specific bridges)
Group names: written by Sonnet from each group's sentences (group_names/{version}.csv); every specific bridge is labelled.
Versions: breadth (default, specific = <15% of firms) | --sonnet (strategic per Sonnet) | --union (either)."""
import sys, os, itertools, textwrap, numpy as np, pandas as pd, networkx as nx, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
plt.rcParams['font.family']='Arial'
ROOT='/Users/brian/Dropbox/Wharton/SystemAct/full_run/fit/full_mapping/'
PAL=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300']; PALN=['blue','orange','green','yellow','pink','dark green']; ISO='#9e9d97'
NODE_ALPHA=0.30                                   # 70% transparent node fill
CFG={
 'LUV':dict(title='Southwest Airlines (LUV) 2015 · Item 1 activity network'),
 'DAL':dict(title='Delta Air Lines (DAL) 2015 · Item 1 activity network'),
 'DIS':dict(title='Walt Disney (DIS) FY2015 · Item 1 activity network',color_by_top=True,
   tops=['MEDIA NETWORKS','PARKS AND RESORTS','STUDIO ENTERTAINMENT','CONSUMER PRODUCTS','INTERACTIVE','INTELLECTUAL PROPERTY PROTECTION']),
 'NFLX':dict(title='Netflix (NFLX) 2015 · Item 1 activity network'),
 **{f'LUV{y}':dict(title=f'Southwest Airlines (LUV) {y} · Item 1 activity network') for y in (2005,2015,2025)},
}
VNAME={'gv4':'v4','gs2':'sonnet2'}                # file-name tag for luv_compare/LUV_{year}_{tag}.png
JUDGE={'breadth':'used by <15% of all 2,494 firms','sonnet':"Sonnet: the firm's text carries strategy information",
       'union':'used by <15% of firms OR strategic per Sonnet','sonnet3':'Sonnet 3.0: label judged SPECIFIC, not GENERAL','manual':'hand-labelled specific',
       'gv4':'Gemini 3.8 Flash, v4 prompt: label names a concrete mechanism',
       'gs2':"Gemini 3.8 Flash, Sonnet 2.0 prompt: firm's text carries strategy information",
       'v4':'Gemini 3.8 Flash, v4 prompt: label names a concrete mechanism','v2':"Gemini 3.8 Flash, Sonnet 2.0 prompt: firm's text carries strategy information"}

def place(radii,gap=0.55):
    """greedy circle packing: largest first at origin, others on the nearest free spot of an elliptical spiral."""
    cen=[]
    for r in radii:
        if not cen: cen.append((0.0,0.0,r)); continue
        t=0.0
        while True:                                   # walk the spiral outward until a free spot is found
            d=0.25*t/(2*np.pi); x,y=d*np.cos(t)*1.35,d*np.sin(t)
            if all(np.hypot(x-a,y-b)>=r+c+gap for a,b,c in cen): break
            t+=0.02
        cen.append((x,y,r))
    return cen

def density(n):
    """size-adaptive constants: big components get more room per node and smaller marks."""
    return max(1.0,(n/120)**0.85), min(1.0,(120/n)**0.5)

def group_names(tk,M):
    f=ROOT+(f'{VER}_w100/group_names.csv' if VER in ('v2','v4') else f'luv_compare/gemini/group_names_{VER}{SFX}.csv' if tk.startswith('LUV2') else f'group_names/{VER}{SFX}.csv'); nm={}
    if os.path.exists(f):
        N=pd.read_csv(f); N=N[N.firm==tk]; nm=dict(zip(N.group.astype(int),N.name))
    return {g:nm.get(g,f'Group {g}') for g in M.group.unique()}

def place_labels(ax,items,ppu,fs):
    """items: (x,y,text). Greedy: try offsets around the node, keep the first box that hits no placed box."""
    boxes=[]; cw=0.50*fs/ppu; lh=1.25*fs/ppu; pad=0.12*fs/ppu
    offs=[(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1),(0,1.6),(0,-1.6),(2.2,0),(-2.2,0),(1.8,2.2),(1.8,-2.2),(-1.8,2.2),(-1.8,-2.2),
          (0,3),(0,-3),(3.5,1),(3.5,-1),(-3.5,1),(-3.5,-1),(2.5,4),(2.5,-4),(-2.5,4),(-2.5,-4),(0,5),(0,-5)]
    offs+=[(round(r*np.cos(t),2),round(r*np.sin(t),2)) for r in (6,7.5,9,11,13) for t in np.linspace(0,2*np.pi,16,endpoint=False)]   # farther spots, joined by a leader line
    for x,y,t in sorted(items,key=lambda v:-len(v[2])):
        w=len(t)*cw; h=lh; best=None
        for dx,dy in offs:
            ox=x+dx*0.6*lh; oy=y+dy*0.6*lh
            x0=ox if dx>0 else (ox-w if dx<0 else ox-w/2); y0=oy-h/2
            b=(x0-pad,y0-pad,x0+w+pad,y0+h+pad)
            if not any(b[0]<c[2] and c[0]<b[2] and b[1]<c[3] and c[1]<b[3] for c in boxes): best=(b,x0,y0,dx,dy); break
        if best is None: dx,dy=1,0; x0=x+0.6*lh; y0=y-h/2; best=((x0,y0,x0+w,y0+h),x0,y0,dx,dy)
        b,x0,y0,dx,dy=best; boxes.append(b)
        ax.text(x0,y0+h/2,t,fontsize=fs,va='center',ha='left',color='#1a1a1a',zorder=8,
                bbox=dict(boxstyle='round,pad=0.06',fc='white',ec='none',alpha=0.72))
        if abs(dx)>1.2 or abs(dy)>1.2:
            ax.plot([x,x0 if dx>=0 else x0+w],[y,y0+h/2],color='#555555',lw=0.3,alpha=0.6,zorder=7)

def draw(tk):
    c=CFG[tk]; DD=ROOT+f'{VER}_w100/data/{tk}/' if VER in ('v2','v4') else ROOT+f'luv_compare/data/{tk}/{VER}{SFX}/' if tk.startswith('LUV2') else BASE+f'{tk}/'
    M=pd.read_csv(DD+'s_p_P_mapping.csv'); L=pd.read_csv(DD+'sentence_links.csv'); B=pd.read_csv(DD+'bridges.csv')
    SPEC=set(B[B.kind=='specific'].parent_label); nseg=dict(zip(B.parent_label,B.n_segments))
    sp=M.groupby('sentence_no').node.agg(lambda x:sorted(set(x)))
    G=nx.Graph()
    for n,g in M.groupby('node'):
        top=g.top_section.mode().iloc[0] if g.top_section.notna().any() else ''
        G.add_node(n,group=int(g.group.iloc[0]),label=g.parent_label.iloc[0],top=top)
    def add(u,v,w):
        if u!=v: G.add_edge(u,v,weight=G[u][v]['weight']+w if G.has_edge(u,v) else w)
    for s,ns in sp.items():
        for u,v in itertools.combinations(ns,2): add(u,v,2)
    for a,b in zip(L.s_i,L.s_j):
        for u in sp[a]:
            for v in sp[b]: add(u,v,1)
    comps=sorted(nx.connected_components(G),key=len,reverse=True)
    assert len(comps)==M.group.nunique(), (len(comps),M.group.nunique())
    multi=M.groupby('group').segment.nunique()
    NAME=group_names(tk,M); WR={g:'\n'.join(textwrap.wrap(v,34 if multi[g]>1 else 26)) for g,v in NAME.items()}
    # ---- layout per component (density-adaptive)
    loc={};radii=[];shrink={}
    for comp in comps:
        n=len(comp); sub=G.subgraph(comp); g=G.nodes[next(iter(comp))]['group']; sp_,sh=density(n); shrink[g]=sh
        if n==1: p={next(iter(comp)):np.zeros(2)}
        else:
            H=sub.copy()
            for u,v,d in H.edges(data=True): d['dist']=1/d['weight']
            p=nx.kamada_kawai_layout(H,weight='dist')
            if n>120: p=nx.spring_layout(H,pos=p,weight=None,k=4.0/np.sqrt(n),iterations=400,seed=11)
            else: p=nx.spring_layout(H,pos=p,weight='weight',k=0.9/np.sqrt(n),iterations=60,seed=11)
        arr=np.array(list(p.values())); arr=arr-arr.mean(0); sc=np.abs(arr).max() or 1
        r=0.15*np.sqrt(n)*sp_ if multi[g]>1 else min(0.32,0.09*np.sqrt(n)) if n>1 else 0.05
        arr=arr/sc*r; rr=max(np.linalg.norm(arr,axis=1).max(),0.05)
        lab=WR[g].split('\n'); big=multi[g]>1; cw=0.05 if big else 0.04; lh=0.075 if big else 0.06
        nb=any(G.nodes[k]['label'] in SPEC for k in p)
        radii.append(max(rr+len(lab)*lh*0.6+(0.35 if nb else 0),max(map(len,lab))*cw/2)); loc[g]=(list(p),arr)
    cen=place(radii); pos={};centers={}
    for comp,(x,y,r) in zip(comps,cen):
        g=G.nodes[next(iter(comp))]['group']; ks,arr=loc[g]; centers[g]=(x,y,r)
        for k,v in zip(ks,arr): pos[k]=np.array([x,y])+v
    # ---- colours
    mg=[g for g in multi.sort_values(ascending=False).index if multi[g]>1]; used=[]
    if c.get('color_by_top') and mg:
        core=mg[0]
        used=[t for t in c['tops'] if any(G.nodes[n]['top']==t and G.nodes[n]['group']==core for n in G)]
        topcol={t:PAL[i] for i,t in enumerate(used)}
        gcol={g:PAL[(len(used)+i)%len(PAL)] for i,g in enumerate([g for g in mg if g!=core])}
        col=lambda n:topcol.get(G.nodes[n]['top'],ISO) if G.nodes[n]['group']==core else gcol.get(G.nodes[n]['group'],ISO)
    else:
        gcol={g:PAL[i%len(PAL)] for i,g in enumerate(mg)}; col=lambda n:gcol.get(G.nodes[n]['group'],ISO)
    # ---- figure sized to the data
    P=np.array(list(pos.values())); X0,X1=P[:,0].min()-0.4,P[:,0].max()+1.6; Y0,Y1=P[:,1].min()-0.3,P[:,1].max()+0.5
    W=float(np.clip(14*(X1-X0)/9,14,30)); Hd=W*(Y1-Y0)/(X1-X0); TOPIN,BOTIN=1.4,0.3
    if PAPER: W=10.0; Hd=W*(Y1-Y0)/(X1-X0); TOPIN,BOTIN=0.05,0.05   # paper panel: fixed width, no header (text goes to the caption)
    FH=Hd+TOPIN+BOTIN
    fig=plt.figure(figsize=(W,FH),dpi=200); ax=fig.add_axes([0,BOTIN/FH,1,Hd/FH]); fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    ppu=W*72/(X1-X0)                              # points per data unit
    # edges: within-segment ties very light grey; ties touching a specific bridge tinted with that bridge's colour
    for u,v,d in G.edges(data=True):
        sh=shrink[G.nodes[u]['group']]; bu=G.nodes[u]['label'] in SPEC; bv=G.nodes[v]['label'] in SPEC; w=min(d['weight'],6)
        if bu or bv:
            ax.plot(*zip(pos[u],pos[v]),color=col(u if bu else v),lw=(0.3+0.08*w)*(0.5+0.5*sh),alpha=0.10+0.22*sh,zorder=1)
        else:
            ax.plot(*zip(pos[u],pos[v]),color='#b5b5b5',lw=(0.2+0.05*w)*(0.5+0.5*sh),alpha=0.05+0.15*sh,zorder=0.5)
    deg=dict(G.degree()); dmax=max(deg.values())
    for n in sorted(G.nodes,key=lambda n:G.nodes[n]['label'] in SPEC):
        isb=G.nodes[n]['label'] in SPEC; d=deg[n]/dmax*60; sh=shrink[G.nodes[n]['group']]
        ax.scatter(*pos[n],s=((70+2.5*d) if isb else (8+1.2*d))*(0.6+0.4*sh),color=to_rgba(col(n),NODE_ALPHA),
                   edgecolors=to_rgba('#111111',0.9) if isb else to_rgba('white',0.0),linewidths=1.0 if isb else 0,zorder=3 if isb else 2)
    lab_nodes=[n for n in G if G.nodes[n]['label'] in SPEC]
    if PAPER: lab_nodes=sorted(lab_nodes,key=lambda n:(-nseg[G.nodes[n]['label']],-deg[n]))[:NLAB]   # paper: NLAB bridges spanning most segments, then highest degree
    items=[(pos[n][0],pos[n][1],f"{G.nodes[n]['label']} ({nseg[G.nodes[n]['label']]})") for n in lab_nodes]
    place_labels(ax,items,ppu,9 if PAPER else 5.4 if len(items)>40 else 6.3)
    for g,(x,y,r) in centers.items():
        big=multi[g]>1; top=max(pos[n][1] for n in G if G.nodes[n]['group']==g)
        ax.text(x,top+(0.22 if big else 0.07),WR[g],ha='center',va='bottom',fontsize=(13 if big else 10) if PAPER else (12 if big else 8.5),linespacing=1.1,fontweight='bold',
                color='#111111',zorder=9,bbox=dict(boxstyle='round,pad=0.18',fc='white',ec='none',alpha=0.8))
    colnote=('\nLargest group coloured by Disney reporting segment: '+', '.join(f'{PALN[i]} = {t.title()}' for i,t in enumerate(used))+'.') if used else ''
    if not PAPER: fig.text(0.01,1-0.1/FH,c['title']+{'sonnet':' · Sonnet (strategy) version','union':' · union version','sonnet3':' · Sonnet 3.0 version','manual':' · manual version','gv4':' · Gemini v4 prompt','gs2':' · Gemini Sonnet-2.0 prompt','v2':' · v2 (Gemini 3.8 Flash, Sonnet-2.0 prompt)','v4':' · v4 (Gemini 3.8 Flash, v4 prompt)'}.get(VER,'')+(' · 100-word rule' if W100 else ''),ha='left',va='top',fontsize=15,fontweight='bold')
    if not PAPER: fig.text(0.01,1-0.45/FH,f'Node = parent (size scales with degree); {len(G)} nodes, {G.number_of_edges():,} edges, {len(comps)} groups. Edge = co-occurrence in the same or a nearby sentence '
            +('(cleaned text: gap ≤100 words, not counting numbers or place names; no subsection rule).\n' if W100 else '(cleaned text: gap ≤45 words, or ≤3 sentences apart in the same subsection).\n')+
            f'Segment = a run of mapped sentences chained by that rule. Bridge = parent in ≥2 segments. Specific bridge ({JUDGE[VER]}; black ring, labelled, (n) = # segments)\n'
            'stays one node and joins its segments into one group; a general bridge is split into one node per segment. Coloured edges touch a specific bridge; grey edges are other ties.\n'+
            ("Group names written by Gemini 3.8 Flash" if VER in VNAME or VER in ('v2','v4') or W100 else "Group names written by Sonnet")+" from the group's sentences; grey groups are single-segment islands."+colnote,
            fontsize=8.2,color='#555555',va='top')
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(X0,X1); ax.set_ylim(Y0,Y1)
    if PAPER:                                     # paper panels: {VER}_w100/paper/{FIRM}_{year}.png, 300 dpi
        od=ROOT+f'{VER}_w100/paper/'; os.makedirs(od,exist_ok=True)
        fig.savefig(od+(f'LUV_{tk[3:]}' if tk.startswith('LUV2') else f'{tk}_2015')+'.png',dpi=300,bbox_inches='tight',pad_inches=0.05,facecolor='white'); plt.close(fig)
        print(f'{tk} {VER} nodes {len(G)} edges {G.number_of_edges()} groups {len(comps)} multi-seg groups {sum(multi>1)} specific {len(SPEC)}/{len(B)} labelled {len(items)}'+colnote.replace(chr(10),' ')); return
    if VER in ('v2','v4'):                        # v2/v4 100-word runs: PNG only, {FIRM}_{year}.png
        fig.savefig(ROOT+f'{VER}_w100/'+(f'LUV_{tk[3:]}' if tk.startswith('LUV2') else f'{tk}_2015')+'.png',bbox_inches='tight',facecolor='white'); plt.close(fig)
        print(tk,VER,'nodes',len(G),'edges',G.number_of_edges(),'groups',len(comps),'specific bridges',len(SPEC),'/',len(B)); return
    if tk.startswith('LUV2'):                     # multi-year comparison: PNG only
        od=ROOT+'luv_compare/'+('w100/' if W100 else ''); os.makedirs(od,exist_ok=True)
        fig.savefig(od+f'LUV_{tk[3:]}_{VNAME.get(VER,VER)}.png',bbox_inches='tight',facecolor='white'); plt.close(fig)
        print(tk,VER,'nodes',len(G),'edges',G.number_of_edges(),'groups',len(comps),'specific bridges',len(SPEC),'/',len(B)); return
    os.makedirs(OUTP,exist_ok=True)
    for ext in (['png'] if W100 else ['png','pdf']):
        for d in [BASE+f'{tk}/',OUTP]: fig.savefig(d+f'{tk.lower()}_2015_activity_network.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print(tk,VER,'nodes',len(G),'edges',G.number_of_edges(),'groups',len(comps),'specific bridges',len(SPEC),'/',len(B))

VER=next((a[2:] for a in sys.argv if a in ('--gv4','--gs2','--v2','--v4')),None) or ('manual' if '--manual' in sys.argv else 'sonnet3' if '--sonnet3' in sys.argv else 'sonnet' if '--sonnet' in sys.argv else 'union' if '--union' in sys.argv else 'breadth')
PAPER='--paper' in sys.argv; NLAB=12
W100='--w100' in sys.argv; SFX='_w100' if W100 else ''
BASE=ROOT+(f'{VER}_version_w100/' if W100 else '' if VER=='breadth' else f'{VER}_version/'); OUTP=ROOT+'network_plot/'+(f'{VER}_version_w100/' if W100 else '' if VER=='breadth' else f'{VER}_version/')
if __name__=='__main__':
    for tk in [a for a in sys.argv[1:] if not a.startswith('--')]: draw(tk)
