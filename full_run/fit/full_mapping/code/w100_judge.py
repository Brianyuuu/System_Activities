"""Gemini 3.8 Flash judges the bridges of the 100-word rule (numbers/place names not counted, no subsection rule)
for LUV 2005/2015/2025 and DAL/DIS/NFLX 2015, one call per firm-year.
  v4 = v4_w100/v4_prompt.txt (1 = SPECIFIC)            -> v4_w100/
  v2 = the Sonnet 2.0 strategy prompt (strategic = 1)    -> v2_w100/
Each folder: {v}_prompt.txt (template), prompts/ (filled prompt per firm-year), raw/ (model output), labels.csv."""
import sys, os, re, json, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from core import ROOT, DATA, clean, pair_gaps, filtered_word_pos, segments
from gemini_call import call
import gemini_judge as gj
RUNS = [('LUV2005', 2005), ('LUV2015', 2015), ('LUV2025', 2025), ('DAL', 2015), ('DIS', 2015), ('NFLX', 2015)]
FIRM = {'LUV': 'Southwest Airlines (LUV)', 'DAL': 'Delta Air Lines (DAL)', 'DIS': 'Walt Disney (DIS)', 'NFLX': 'Netflix (NFLX)'}
V4_OLD = '(Item 1, fiscal 2015) of four firms: Southwest Airlines (LUV), Delta Air Lines (DAL), Walt Disney (DIS) and Netflix (NFLX).'

def bridge_list(tk):
    """Bridges under the 100-word rule (parents in >= 2 segments), computed directly; the list is judge-independent
    (previously read from the breadth run's bridges.csv). Order: most segments first, then label."""
    D = clean(tk); S = pd.read_csv(DATA(tk) + 'sentences.csv'); M = pd.read_csv(DATA(tk) + '_map_with_sentence_no.csv')
    seg = segments(S, pair_gaps(filtered_word_pos(S, D['C']), 'c'), wthr=100, k=-1)
    M['segment'] = M.sentence_no.map(dict(zip(S.sentence_no, seg)))
    n = M.groupby('parent_label').segment.nunique(); n = n[n > 1]
    return pd.DataFrame({'parent_label': n.index, 'n_segments': n.values}).sort_values(['n_segments', 'parent_label'], ascending=[False, True])

def bridges(tk):
    B = bridge_list(tk); M = pd.read_csv(DATA(tk) + '_map_with_sentence_no.csv'); rows = []
    for i, p in enumerate(B.parent_label, 1):
        x = M[M.parent_label == p].sort_values('sentence_no')
        rows.append(dict(id=i, firm=tk, parent_label=p, phrases='; '.join(dict.fromkeys(x.phrase)),
                         sentences=' || '.join(list(dict.fromkeys(x.original_sentence))[:3])))
    return pd.DataFrame(rows)

def prompt_v4(tk, y, B):
    t = tk[:3] if tk.startswith('LUV') else tk
    p = gj.V4.replace(V4_OLD, f'(Item 1, fiscal {y}) of one firm: {FIRM[t]}.').replace('(248 lines in total)', f'({len(B)} lines in total)')
    assert 'four firms' not in p and '248' not in p
    return p.rstrip() + '\nInput\n' + '\n'.join(f'{t}|{l}' for l in B.parent_label) + '\n'

def parse_v4(tk, txt, B):
    t = tk[:3] if tk.startswith('LUV') else tk; got = {}
    for line in txt.strip().splitlines():
        m = re.match(rf'\s*{t}\|(.+)\|\s*([01])\s*$', line.strip())
        if m: got[m.group(1).strip()] = int(m.group(2))
    miss = set(B.parent_label) - set(got); assert not miss, f'{tk} missing {len(miss)}: {list(miss)[:5]}'
    return B.assign(specific=B.parent_label.map(got))[['firm', 'parent_label', 'specific']]

def prompt_v2(tk, y, B):
    t = tk[:3] if tk.startswith('LUV') else tk
    p = gj.S2.replace('- firm: Southwest Airlines (LUV), fiscal {year}', f'- firm: {FIRM[t]}, fiscal {{year}}')
    return p.format(year=y, n=len(B), rows=B.assign(firm=FIRM[t])[['id', 'firm', 'parent_label', 'phrases', 'sentences']].to_csv(index=False))

def parse_v2(tk, txt, B):
    J = pd.DataFrame(json.loads(txt)).drop_duplicates('id').set_index('id')
    miss = set(B.id) - set(J.index); assert not miss, f'{tk} missing ids {sorted(miss)[:10]}'
    R = B.set_index('id').join(J[['sonnet_kind', 'confidence', 'reason']]); R['specific'] = (R.sonnet_kind == 'strategic').astype(int)
    return R.reset_index()[['firm', 'parent_label', 'specific', 'sonnet_kind', 'confidence', 'reason']]

if __name__ == '__main__':
    for v in [a for a in sys.argv[1:]] or ['v4', 'v2']:
        out = ROOT + f'{v}_w100/'; [os.makedirs(out + d, exist_ok=True) for d in ('prompts', 'raw', 'data')]
        if v == 'v4': open(out + 'v4_prompt.txt', 'w').write(gj.V4)
        else: open(out + 'v2_prompt.txt', 'w').write(gj.S2.replace('- firm: Southwest Airlines (LUV), fiscal {year}', '- firm: {firm}, fiscal {year}'))
        res = []
        for tk, y in RUNS:
            B = bridges(tk)
            p = (prompt_v4 if v == 'v4' else prompt_v2)(tk, y, B)
            txt, mv, use = call(p) if v == 'v4' else call(p, json_schema=gj.SCHEMA)
            name = f'LUV_{y}' if tk.startswith('LUV2') else f'{tk}_{y}'
            open(out + f'prompts/{name}.txt', 'w').write(p); open(out + f'raw/{name}.txt', 'w').write(txt)
            r = (parse_v4 if v == 'v4' else parse_v2)(tk, txt, B); res.append(r)
            print(f'{v} {name}: {mv}; {r.specific.sum()} specific / {len(r)} bridges; tokens in {use.get("promptTokenCount")} out {use.get("candidatesTokenCount")}')
        pd.concat(res).to_csv(out + 'labels.csv', index=False)
