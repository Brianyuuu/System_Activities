"""Judge LUV 2005/2015/2025 bridges with Gemini 3.8 Flash under two prompts.
gv4 : gemini_judge_4/v4_prompt.txt (label-only, 1 = SPECIFIC / 0 = GENERAL)
gs2 : the Sonnet 2.0 strategy prompt (firm's phrases + sentences; strategic = specific)
Only the firm/year/line-count/IO wording is adapted; the judging text is kept verbatim.
Outputs: luv_compare/gemini/{gv4,gs2}_labels.csv (firm,parent_label,specific,...), prompts/ and raw/ for audit."""
import sys, os, json, re, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from core import ROOT, DATA
from gemini_call import call
OUT = ROOT + 'luv_compare/gemini/'; os.makedirs(OUT + 'prompts', exist_ok=True); os.makedirs(OUT + 'raw', exist_ok=True)
YEARS = [2005, 2015, 2025]

def bridges(y):
    tk = f'LUV{y}'; B = pd.read_csv(DATA(tk) + 'breadth/bridges.csv'); M = pd.read_csv(DATA(tk) + '_map_with_sentence_no.csv')
    rows = []
    for i, p in enumerate(B.parent_label, 1):
        x = M[M.parent_label == p].sort_values('sentence_no')
        rows.append(dict(id=i, firm=tk, parent_label=p, phrases='; '.join(dict.fromkeys(x.phrase)),
                         sentences=' || '.join(list(dict.fromkeys(x.original_sentence))[:3])))
    return pd.DataFrame(rows)

# ---------- gv4 ----------
V4 = open(ROOT + 'v4_w100/v4_prompt.txt').read()   # was gemini_judge_4/v4_prompt.txt (identical; archived)
def prompt_v4(y, B):
    p = V4.replace('(Item 1, fiscal 2015) of four firms: Southwest Airlines (LUV), Delta Air Lines (DAL), Walt Disney (DIS) and Netflix (NFLX).',
                   f'(Item 1, fiscal {y}) of one firm: Southwest Airlines (LUV).')
    p = p.replace('(248 lines in total)', f'({len(B)} lines in total)')
    assert 'four firms' not in p and '248' not in p
    return p.rstrip() + '\nInput\n' + '\n'.join(f'LUV|{l}' for l in B.parent_label) + '\n'

def parse_v4(txt, B):
    got = {}
    for line in txt.strip().splitlines():
        m = re.match(r'\s*LUV\|(.+)\|\s*([01])\s*$', line.strip())
        if m: got[m.group(1).strip()] = int(m.group(2))
    miss = set(B.parent_label) - set(got)
    assert not miss, f'missing {len(miss)}: {list(miss)[:5]}'
    return B.assign(specific=B.parent_label.map(got))[['firm', 'parent_label', 'specific']]

# ---------- gs2 ----------
S2 = """You are acting as a human coder doing a strategy-content analysis of 10-K business descriptions (Item 1, fiscal {year}). Classify each row by your own reading and judgment. Do not use code, keyword rules, or heuristics to classify; read every row and decide.

## Input
The rows below ({n} rows), as CSV.

Columns:
- id
- firm: Southwest Airlines (LUV), fiscal {year}
- parent_label: an activity category from a taxonomy, which this firm's 10-K text was mapped to
- phrases: the firm's own activity phrases mapped to that label
- sentences: up to 3 of the firm's actual 10-K sentences containing those phrases, separated by " || "

## The question
For this firm, does this activity, as the firm describes it, carry information about the firm's STRATEGY?

Strategy means the choices the firm makes about how it competes and creates value, and that distinguish its approach. This covers what it offers and to whom, how it delivers that, its pricing and positioning, its scope (segments, geographies, vertical integration), its partnerships and alliances, its resource commitments, and how its activities fit together.

- **STRATEGIC:** the firm's description of this activity reveals a deliberate choice about how it competes or creates value. A practice that other firms could also adopt, or a policy that sounds ordinary, can still be strategic. What matters is whether the firm's text tells you something about its strategic choices. Examples:
  - a firm's choice not to charge bag or change fees, which reveals a pricing and positioning choice;
  - building a loyalty program around partner airlines;
  - owning a refinery to supply jet fuel;
  - exploiting franchises across parks, merchandise and media.
- **NON-STRATEGIC:** the activity carries little or no information about the firm's strategic choices. Examples:
  - routine administration, compliance or boilerplate ("manage contracts" used for generic contract mentions);
  - generic descriptions of being in business ("provide services", "make payments") that would read the same for any firm and say nothing about how this firm competes;
  - regulatory obligations the firm merely complies with.

How to judge:
- Judge the firm's text, i.e. the phrases and sentences, not how unusual the label sounds. A broad label can be strategic if the firm's phrases under it describe a real strategic choice, and a narrow-sounding label can be non-strategic if the text is incidental.
- If a case is borderline, decide anyway and give confidence "low".

## Output
Return a JSON array with one object per input row ({n} objects), with fields:
id, firm, parent_label, sonnet_kind, confidence, reason
- sonnet_kind: strategic or non-strategic
- confidence: high, medium or low
- reason: at most 15 words naming the strategic choice, or why there is none
- Copy id, firm and parent_label exactly. Include all {n} rows.

## Rows
{rows}
"""
SCHEMA = {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'id': {'type': 'INTEGER'}, 'firm': {'type': 'STRING'}, 'parent_label': {'type': 'STRING'},
    'sonnet_kind': {'type': 'STRING', 'enum': ['strategic', 'non-strategic']},
    'confidence': {'type': 'STRING', 'enum': ['high', 'medium', 'low']}, 'reason': {'type': 'STRING'}},
    'required': ['id', 'firm', 'parent_label', 'sonnet_kind', 'confidence', 'reason']}}
def prompt_s2(y, B):
    return S2.format(year=y, n=len(B), rows=B.assign(firm='Southwest Airlines (LUV)')[['id', 'firm', 'parent_label', 'phrases', 'sentences']].to_csv(index=False))

def parse_s2(txt, B):
    J = pd.DataFrame(json.loads(txt)); J = J.drop_duplicates('id').set_index('id')
    miss = set(B.id) - set(J.index); assert not miss, f'missing ids {sorted(miss)[:10]}'
    R = B.set_index('id').join(J[['parent_label', 'sonnet_kind', 'confidence', 'reason']], rsuffix='_g')
    bad = R[R.parent_label != R.parent_label_g]
    if len(bad): print('   label copy mismatches (kept by id):', len(bad))
    R['specific'] = (R.sonnet_kind == 'strategic').astype(int)
    return R.reset_index()[['firm', 'parent_label', 'specific', 'sonnet_kind', 'confidence', 'reason']]

if __name__ == '__main__':
    which = sys.argv[1:] or ['gv4', 'gs2']
    for j in which:
        res = []
        for y in YEARS:
            B = bridges(y)
            if j == 'gv4': p = prompt_v4(y, B); txt, mv, use = call(p)
            else: p = prompt_s2(y, B); txt, mv, use = call(p, json_schema=SCHEMA)
            open(OUT + f'prompts/{j}_{y}.txt', 'w').write(p); open(OUT + f'raw/{j}_{y}.txt', 'w').write(txt)
            r = (parse_v4 if j == 'gv4' else parse_s2)(txt, B); res.append(r)
            print(f'{j} {y}: model {mv}; {r.specific.sum()} specific / {len(r)} bridges; tokens in {use.get("promptTokenCount")} out {use.get("candidatesTokenCount")} think {use.get("thoughtsTokenCount")}')
        pd.concat(res).to_csv(OUT + f'{j}_labels.csv', index=False)
