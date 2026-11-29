"""Gemini 3.8 Flash writes a short name for every group (multi-segment groups and single-segment islands)
from the group's own Item 1 sentences. Output: luv_compare/gemini/group_names_{gv4,gs2}[_w100].csv; --manual --w100 -> group_names/manual_w100.csv (firm, group, name)."""
import sys, os, json, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from core import ROOT, DATA
from gemini_call import call
OUT = ROOT + 'luv_compare/gemini/'
P = """You are naming groups of sentences from {firm} fiscal {year} 10-K business description (Item 1).
Each group below is a set of nearby sentences that describe related activities. Write a short, specific name for each group
(3 to 8 words) that says what the group is about, using the firm's own subject matter. Style examples:
"Point-to-point network, fleet, and fuel efficiency", "Bags fly free and no-fee marketing", "Insurance: cyber and war-risk coverage".
Avoid generic names like "Business operations" or "Company overview". Return a JSON array with one object per group: group, name.

{groups}
"""
SCHEMA = {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {'group': {'type': 'INTEGER'}, 'name': {'type': 'STRING'}}, 'required': ['group', 'name']}}
FN = {'LUV': "Southwest Airlines' (LUV)", 'DAL': "Delta Air Lines' (DAL)", 'DIS': "Walt Disney's (DIS)", 'NFLX': "Netflix's (NFLX)"}
SFX = '_w100' if '--w100' in sys.argv else ''
for j in [a.lstrip('-') for a in sys.argv[1:] if a != '--w100'] or ['gv4', 'gs2']:
    rows = []
    runs = [(t, y, ROOT + f'{j}_w100/data/{t}/') for t, y in [('LUV2005', 2005), ('LUV2015', 2015), ('LUV2025', 2025), ('DAL', 2015), ('DIS', 2015), ('NFLX', 2015)]] if j in ('v2', 'v4') else \
        [('LUV', 2015, ROOT + f'manual_version{SFX}/{t}/') if t == 'LUV' else (t, 2015, ROOT + f'manual_version{SFX}/{t}/') for t in ('LUV', 'DAL', 'DIS', 'NFLX')] if j == 'manual' \
        else [(f'LUV{y}', y, DATA(f'LUV{y}') + f'{j}{SFX}/') for y in (2005, 2015, 2025)]
    for tk, y, dd in runs:
        M = pd.read_csv(dd + 's_p_P_mapping.csv')
        txt = []
        for g, x in M.sort_values('sentence_no').groupby('group'):
            sents = list(dict.fromkeys(x.original_sentence))
            txt.append(f'### Group {g} ({x.segment.nunique()} segment(s), {len(sents)} sentences)\n' + '\n'.join('- ' + s for s in sents))
        out, mv, _ = call(P.format(firm=FN[tk[:3] if tk.startswith('LUV') else tk], year=y, groups='\n\n'.join(txt)), json_schema=SCHEMA)
        N = pd.DataFrame(json.loads(out)).drop_duplicates('group')
        assert set(N.group) == set(M.group), (set(M.group) - set(N.group))
        N.insert(0, 'firm', tk); rows.append(N)
        print(j, y, mv, '|', ' / '.join(N.sort_values('group').name))
    pd.concat(rows)[['firm', 'group', 'name']].to_csv(ROOT + f'{j}_w100/group_names.csv' if j in ('v2', 'v4') else ROOT + f'group_names/manual{SFX}.csv' if j == 'manual' else OUT + f'group_names_{j}{SFX}.csv', index=False)
