"""Community detection on the weighted parent network (100-word rule, v2 / v4 bridge labels).
Graph = the same one plot.py draws: node = parent (general bridges split per segment), edge weight =
+2 per shared sentence, +1 per linked sentence pair (u in a, v in b), summed.
Communities = Leiden (leidenalg, RBConfiguration = weighted modularity), resolution 1.0, seed 1, iterated to
convergence; sensitivity at 0.5 / 2.0 is recorded. (Replaced Louvain on 2026-11-23: same or near-identical partitions,
Leiden guarantees connected communities.)
Names = Gemini 3.8 Flash, from each community's main parents and most concentrated sentences.
Run: python community.py v4 v2 [--no-names]
Out: {v}_w100/community/communities.csv, names.csv, sensitivity.csv"""
import sys, os, json, itertools, pandas as pd, networkx as nx, igraph as ig, leidenalg as la
sys.path.insert(0, os.path.dirname(__file__)); from core import ROOT
RUNS = [('LUV2005', 2005), ('LUV2015', 2015), ('LUV2025', 2025), ('DAL', 2015), ('DIS', 2015), ('NFLX', 2015)]
FIRM = {'LUV': "Southwest Airlines' (LUV)", 'DAL': "Delta Air Lines' (DAL)", 'DIS': "Walt Disney's (DIS)", 'NFLX': "Netflix's (NFLX)"}
RES, SEED = 1.0, 1

def build_graph(d):
    """d = {v}_w100/data/{tk}/ ; returns M (mapping), L (sentence links), sp (sentence -> nodes), G (weighted graph)."""
    M = pd.read_csv(d + 's_p_P_mapping.csv'); L = pd.read_csv(d + 'sentence_links.csv')
    sp = M.groupby('sentence_no').node.agg(lambda x: sorted(set(x)))
    G = nx.Graph()
    for n, g in M.groupby('node'):
        G.add_node(n, label=g.parent_label.iloc[0], group=int(g.group.iloc[0]),
                   top=g.top_section.mode().iloc[0] if g.top_section.notna().any() else '')
    def add(u, v, w):
        if u != v: G.add_edge(u, v, weight=G[u][v]['weight'] + w if G.has_edge(u, v) else w)
    for s, ns in sp.items():
        for u, v in itertools.combinations(ns, 2): add(u, v, 2)
    for a, b in zip(L.s_i, L.s_j):
        for u in sp[a]:
            for v in sp[b]: add(u, v, 1)
    return M, L, sp, G

def communities(G, res=RES):
    nodes = list(G); idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in G.edges()]); g.es['weight'] = [d['weight'] for *_, d in G.edges(data=True)]
    p = la.find_partition(g, la.RBConfigurationVertexPartition, weights='weight', resolution_parameter=res, seed=SEED, n_iterations=-1)
    C = [set(nodes[i] for i in c) for c in p]
    C = sorted(C, key=lambda c: (-len(c), min(c)))                 # id 1 = largest
    return {n: i for i, c in enumerate(C, 1) for n in c}, C

def name_prompt(tk, y, M, G, cm):
    out = []
    for k in sorted(set(cm.values())):
        nodes = [n for n in G if cm[n] == k]; sub = G.subgraph(nodes)
        wd = dict(sub.degree(weight='weight'))
        labels = list(dict.fromkeys(G.nodes[n]['label'] for n in sorted(nodes, key=lambda n: -wd[n])))[:15]
        x = M[M.node.isin(nodes)].groupby('sentence_no').agg(k=('node', 'nunique'), s=('original_sentence', 'first'))
        sents = x.sort_values('k', ascending=False).s.head(4).tolist()
        out.append(f'### Community {k} ({len(nodes)} activity nodes)\nMain activities: ' + '; '.join(labels) +
                   '\nSentences:\n' + '\n'.join('- ' + s for s in sents))
    t = tk[:3] if tk.startswith('LUV') else tk
    return (f"You are naming clusters of business activities from {FIRM[t]} fiscal {y} 10-K business description (Item 1).\n"
            "Each community below is a set of activities that the text describes close together. For each community write a short, "
            "specific name (3 to 8 words) that says what it is about, using the firm's own subject matter. Style examples: "
            '"Point-to-point network, fleet, and fuel efficiency", "Bags fly free and no-fee marketing", "Insurance: cyber and war-risk coverage". '
            'Avoid generic names like "Business operations". Different communities must get different names. '
            "Return a JSON array with one object per community: community, name.\n\n" + '\n\n'.join(out) + '\n')

SCHEMA = {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {'community': {'type': 'INTEGER'}, 'name': {'type': 'STRING'}},
                                     'required': ['community', 'name']}}

if __name__ == '__main__':
    names_on = '--no-names' not in sys.argv
    if names_on: from gemini_call import call
    for v in [a for a in sys.argv[1:] if not a.startswith('--')] or ['v4', 'v2']:
        od = ROOT + f'{v}_w100/community/'; os.makedirs(od, exist_ok=True)
        rows, sens, nm = [], [], []
        for tk, y in RUNS:
            M, L, sp, G = build_graph(ROOT + f'{v}_w100/data/{tk}/')
            for r in (0.5, 1.0, 2.0):
                _, C = communities(G, r)
                sens.append(dict(firm=tk, resolution=r, communities=len(C), modularity=round(nx.community.modularity(G, C, weight='weight'), 3)))
            cm, C = communities(G)
            seg = M.groupby('node').segment.agg(lambda x: ','.join(map(str, sorted(set(x)))))
            for n in G:
                rows.append(dict(firm=tk, node=n, parent_label=G.nodes[n]['label'], community=cm[n], group=G.nodes[n]['group'], segments=seg[n]))
            print(f'{v} {tk}: {len(C)} communities (sizes {[len(c) for c in C]}), {M.group.nunique()} groups')
            if names_on:
                txt, mv, _ = call(name_prompt(tk, y, M, G, cm), json_schema=SCHEMA)
                N = pd.DataFrame(json.loads(txt)).drop_duplicates('community')
                assert set(N.community) == set(cm.values()), set(cm.values()) - set(N.community)
                N.insert(0, 'firm', tk); nm.append(N[['firm', 'community', 'name']])
                print('   ', ' / '.join(f'{r.community}: {r.name}' for r in N.sort_values('community').itertuples()))
        pd.DataFrame(rows).to_csv(od + 'communities.csv', index=False); pd.DataFrame(sens).to_csv(od + 'sensitivity.csv', index=False)
        if names_on: pd.concat(nm).to_csv(od + 'names.csv', index=False)
