"""Phrase -> original sentence -> parent (taxonomy v4) for one firm's 2015 Item 1.
Same construction as the LUV map: direct = 2015 phrases; refill_donor = phrases from other years whose
source sentence reappears in the 2015 Item 1 (matrix_3.8_refill donor rows). v1 parents -> v4 via map_v1_to_v4."""
import csv, gzip, re, sys, os, pandas as pd
csv.field_size_limit(2**30)
ROOT='/Users/brian/Dropbox/Wharton/SystemAct/full_run/'
SRC=ROOT+'fit/full_mapping/raw_text_mapping/src/'
V4=pd.read_csv(ROOT+'matrix/matrix_3.8_refill_v4merge/_records/taxonomy/map_v1_to_v4.csv')
v4=dict(zip(V4.v1_parent_id,zip(V4.v4_parent_id,V4.v4_parent_label)))
FIRMS={'LUV':('R1000C004181','0000092380-16-000175','airlines','airlines.xlsx'),
       'DAL':('R1000C020569','0000027904-16-000018','airlines','airlines.xlsx'),
       'DIS':('R1000C020587','0001001039-15-000255','entertainment','entertainment.xlsx'),
       'NFLX':('R1000C043145','0001065280-16-000047','entertainment','entertainment.xlsx'),
       'LUV2005':('R1000C004181','0000950134-06-001553','airlines','airlines.xlsx'),
       'LUV2015':('R1000C004181','0000092380-16-000175','airlines','airlines.xlsx'),
       'LUV2025':('R1000C004181','0000092380-26-000004','airlines','airlines.xlsx')}
YEAR=lambda tk:int(tk[-4:]) if tk[-4:].isdigit() else 2015
SHEET=lambda tk:re.sub(r'\d{4}$','',tk)
norm=lambda s:re.sub(r'\s+',' ',str(s)).strip()

def build(tk,year=None):
    year=year or YEAR(tk); cid,acc,ind,wb=FIRMS[tk]
    P=pd.read_csv(SRC+f'pairs_{cid}.csv.gz',dtype=str)
    cache={}
    def sentence(path,row):
        local=SRC+'ds/'+cid+'/'+path.split(f'/{cid}/',1)[1]
        if local not in cache:
            with open(local,encoding='utf-8-sig',newline='') as f: cache[local]=list(csv.DictReader(f))
        r=cache[local][int(row)-1]; return r['original_sentence'],r.get('prior_context','')
    D0=pd.read_csv(SRC+f'donor_{ind}.tsv.gz',sep='\t',dtype=str); D0=D0[(D0.company_id==cid)&(D0.year==str(year))]
    P=P[(P.fiscal_year==str(year))|P.source_record_id.isin(D0.donor_phrase_id)].copy()   # only rows we need
    P[['original_sentence','prior_context']]=[sentence(a,b) for a,b in zip(P.source_csv,P.source_row)]
    body=open(SRC+f'{acc}_item1.md').read(); body=body.split('\n---\n',1)[1] if body.startswith('---') else body
    T=norm(body)
    # direct
    d=P[P.fiscal_year==str(year)].copy(); d['evidence_type']='direct'; d['source_year']=d.fiscal_year
    d['phrase_id']=d.source_record_id
    # refill donors
    D=pd.read_csv(SRC+f'donor_{ind}.tsv.gz',sep='\t',dtype=str); D=D[(D.company_id==cid)&(D.year==str(year))]
    src=P.drop_duplicates(['source_record_id']).set_index('source_record_id')
    miss=D[~D.donor_phrase_id.isin(src.index)]
    if len(miss): print(tk,'donor phrases without source row:',len(miss))
    D=D[D.donor_phrase_id.isin(src.index)]
    r=src.loc[D.donor_phrase_id]
    R=pd.DataFrame({'parent_id':D.parent_id.values,'parent_label':D.parent_label.values,'phrase_id':D.phrase_id.values,
                    'phrase':D.phrase.values,'evidence_type':'refill_donor','source_year':D.donor_year.values,
                    'source_record_id':D.donor_phrase_id.values,'accession':r.accession.values,
                    'original_sentence':r.original_sentence.values,'prior_context':r.prior_context.values,
                    'source_csv':r.source_csv.values,'source_row':r.source_row.values})
    A=pd.concat([d[R.columns],R],ignore_index=True)
    A['found']=[norm(s) in T for s in A.original_sentence]
    # v1 -> v4
    A['parent_id'],A['parent_label']=zip(*[v4.get(p,(p,l)) for p,l in zip(A.parent_id,A.parent_label)])
    A=A.drop_duplicates(['parent_id','phrase_id','original_sentence']).rename(columns={'accession':'source_accession'})
    m=pd.read_excel(ROOT+f'matrix/matrix_3.8_refill_v4merge/{wb}',sheet_name=SHEET(tk))
    on=set(m.loc[m[year]==1,'Parent label'])
    A['parent_in_matrix']=A.parent_label.isin(on)
    got=set(A.parent_label)
    print(f'{tk}: rows {len(A)} (direct {sum(A.evidence_type=="direct")}, refill {sum(A.evidence_type=="refill_donor")}); '
          f'phrases {A.phrase.nunique()}; sentences {A.original_sentence.nunique()}; sentence not found in Item1 {(~A.found).sum()} rows')
    print(f'   parents {len(got)}; matrix {year} parents {len(on)}; in both {len(got&on)}; matrix-only {len(on-got)}; map-only {len(got-on)}')
    if on-got: print('   matrix-only:',sorted(on-got)[:15])
    return A
if __name__=='__main__':
    os.makedirs(ROOT+'fit/full_mapping/raw_text_mapping/maps',exist_ok=True)
    for tk in sys.argv[1:]:
        A=build(tk); A.to_csv(ROOT+f'fit/full_mapping/raw_text_mapping/maps/{SHEET(tk)}_{YEAR(tk)}_pairs_with_original_sentences.csv' if tk[-4:].isdigit() else ROOT+f'fit/full_mapping/raw_text_mapping/maps/{tk}_2015_pairs_with_original_sentences.csv',index=False)
