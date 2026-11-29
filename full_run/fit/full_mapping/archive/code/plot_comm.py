"""Community view of the weighted parent network (100-word rule).  Run: python plot_comm.py v4 v2
Differences from plot.py:
  colour  = Leiden community (community.py), numbered; legend lists names. Grey = island (single-segment
            component that is one community).
  length  = every component is laid out WITH weights (log(1+w)), also the big ones (>120 nodes)
            that plot.py lays out without weights. Heavier ties sit closer.
  width   = linear in log(1+w) over the firm's range (0.1-1.7 pt); opacity rises with weight too.
            Edges inside a community take its colour; edges between communities are grey.
Out: {v}_w100/community/{FIRM}_{year}.png"""
import sys, os, numpy as np, pandas as pd, networkx as nx, matplotlib
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:]]           # plot.py parses argv at import: harmless (no tickers drawn)
sys.path.insert(0, os.path.dirname(__file__))
from core import ROOT
from community import build_graph, RUNS
from plot import place, place_labels, CFG
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
plt.rcParams['font.family'] = 'Arial'
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#7b5ea7', '#0f8b8d',
       '#a0522d', '#d62728', '#5d6d7e', '#b8860b', '#17becf', '#8c564b']
ISO = '#9e9d97'; NLAB = 12

def draw(v, tk, y):
    M, L, sp, G = build_graph(ROOT + f'{v}_w100/data/{tk}/')
    C = pd.read_csv(ROOT + f'{v}_w100/community/communities.csv'); C = C[C.firm == tk]
    cm = dict(zip(C.node, C.community))
    N = pd.read_csv(ROOT + f'{v}_w100/community/names.csv'); N = dict(zip(N[N.firm == tk].community, N[N.firm == tk].name))
    B = pd.read_csv(ROOT + f'{v}_w100/data/{tk}/bridges.csv'); SPEC = set(B[B.kind == 'specific'].parent_label); nseg = dict(zip(B.parent_label, B.n_segments))
    nsegc = M.groupby('node').segment.nunique()
    for u, w, d in G.edges(data=True): d['lw'] = np.log1p(d['weight'])
    LMAX = max(d['lw'] for *_, d in G.edges(data=True))
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    # island = component that is a single community and a single segment
    island = {}
    for comp in comps:
        ks = {cm[n] for n in comp}; segs = set(M[M.node.isin(comp)].segment)
        for k in ks: island[k] = len(ks) == 1 and len(segs) == 1
    colored = [k for k in sorted(set(cm.values())) if not island[k]]
    assert len(colored) <= len(PAL), (tk, len(colored))
    col = {k: PAL[i] for i, k in enumerate(colored)}; col.update({k: ISO for k in island if island[k]})
    # ---- layout: per component, weighted (log) for all sizes
    loc, radii = {}, []
    for comp in comps:
        n = len(comp); H = G.subgraph(comp).copy()
        if n == 1: p = {next(iter(comp)): np.zeros(2)}
        else:
            for a, b, d in H.edges(data=True): d['dist'] = 1 / d['lw']
            p = nx.kamada_kawai_layout(H, weight='dist')
            p = nx.spring_layout(H, pos=p, weight='lw', k=(3.0 if n > 120 else 0.9) / np.sqrt(n), iterations=300 if n > 120 else 80, seed=11)
        arr = np.array(list(p.values())); arr = arr - arr.mean(0); sc = np.abs(arr).max() or 1
        multi = len(set(M[M.node.isin(comp)].segment)) > 1
        r = 0.16 * np.sqrt(n) * max(1.0, (n / 120) ** 0.6) if multi else min(0.32, 0.09 * np.sqrt(n)) if n > 1 else 0.05
        arr = arr / sc * r; loc[id(comp)] = (list(p), arr); radii.append(np.linalg.norm(arr, axis=1).max() + (0.35 if multi else 0.25))
    pos = {}
    for comp, (x, y0, _) in zip(comps, place(radii)):
        ks, arr = loc[id(comp)]
        for k, a in zip(ks, arr): pos[k] = np.array([x, y0]) + a
    # ---- figure: network axes + legend axes
    P = np.array(list(pos.values())); X0, X1 = P[:, 0].min() - 0.4, P[:, 0].max() + 0.9; Y0, Y1 = P[:, 1].min() - 0.3, P[:, 1].max() + 0.4
    GW = 10.0; GH = GW * (Y1 - Y0) / (X1 - X0); LW = 3.6; nk = len(cm and set(cm.values()))
    GH = max(GH, 0.30 * nk + 0.6); FW = GW + LW; TOP = 0.75; FH = GH + TOP
    fig = plt.figure(figsize=(FW, FH), dpi=250); fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, GW / FW, GH / FH]); ax.set_facecolor('white')
    ppu = GW * 72 / (X1 - X0)
    for u, w, d in sorted(G.edges(data=True), key=lambda e: e[2]['lw']):
        t = d['lw'] / LMAX; same = cm[u] == cm[w]
        c = col[cm[u]] if same and not island[cm[u]] else '#9a9a9a'
        ax.plot(*zip(pos[u], pos[w]), color=c, lw=0.1 + 1.6 * t, alpha=(0.05 + 0.55 * t) if same else (0.04 + 0.30 * t), zorder=1 + t,
                solid_capstyle='round')
    deg = dict(G.degree(weight='weight')); dmax = max(deg.values())
    for n in sorted(G, key=lambda n: G.nodes[n]['label'] in SPEC):
        isb = G.nodes[n]['label'] in SPEC; s = (60 + 160 * deg[n] / dmax) if isb else (6 + 60 * deg[n] / dmax)
        ax.scatter(*pos[n], s=s, color=to_rgba(col[cm[n]], 0.45), edgecolors=to_rgba('#111111', 0.9) if isb else 'none',
                   linewidths=1.0 if isb else 0, zorder=4 if isb else 3)
    lab = sorted([n for n in G if G.nodes[n]['label'] in SPEC], key=lambda n: (-nseg[G.nodes[n]['label']], -deg[n]))[:NLAB]
    place_labels(ax, [(pos[n][0], pos[n][1], f"{G.nodes[n]['label']} ({nseg[G.nodes[n]['label']]})") for n in lab], ppu, 8)
    for k in sorted(set(cm.values())):                             # numbered badge at each community's centre
        xy = np.median(np.array([pos[n] for n in G if cm[n] == k]), axis=0)
        ax.text(*xy, str(k), ha='center', va='center', fontsize=9, fontweight='bold', color='white', zorder=10,
                bbox=dict(boxstyle='circle,pad=0.25', fc=col[k], ec='white', lw=1.0))
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
    # legend
    lg = fig.add_axes([GW / FW, 0, LW / FW, GH / FH]); lg.axis('off'); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
    step = min(0.065, 0.95 / max(nk, 1)); yy = 0.97
    for k in sorted(set(cm.values())):
        nn = sum(1 for n in G if cm[n] == k)
        lg.text(0.02, yy, str(k), ha='center', va='center', fontsize=8, fontweight='bold', color='white',
                bbox=dict(boxstyle='circle,pad=0.2', fc=col[k], ec='none'))
        import textwrap
        lg.text(0.08, yy, '\n'.join(textwrap.wrap(f'{N.get(k, "Community " + str(k))} ({nn})', 46)), ha='left', va='center', fontsize=8.2, color='#1a1a1a')
        yy -= step
    t = CFG[tk]['title'].replace(' · Item 1 activity network', '')
    fig.text(0.005, 1 - 0.08 / FH, f'{t} · Item 1 activities network · {v} bridges · Leiden communities', fontsize=14, fontweight='bold', va='top')
    fig.text(0.005, 1 - 0.40 / FH,
             f'{len(G)} nodes, {G.number_of_edges():,} edges, {len(comps)} components, {len(set(cm.values()))} communities (Leiden, resolution 1). '
             'Colour = community (grey = single-segment island). Layout uses log(1+weight) for every component: heavier ties sit closer.\n'
             'Line width and opacity rise with log(1+weight); coloured lines are ties inside a community, grey lines link communities. '
             f'Black ring = specific bridge ({NLAB} labelled, (n) = # segments). Names by Gemini 3.8 Flash.',
             fontsize=8, color='#555555', va='top')
    name = f'LUV_{y}' if tk.startswith('LUV2') else f'{tk}_{y}'
    fig.savefig(ROOT + f'{v}_w100/community/{name}.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
    print(v, name, 'communities', len(set(cm.values())), 'coloured', len(colored))

if __name__ == '__main__':
    for v in [a for a in sys.argv[1:] if not a.startswith('--')] or ['v4', 'v2']:
        for tk, y in RUNS: draw(v, tk, y)
