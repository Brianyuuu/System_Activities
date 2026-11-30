"""Regression table: parent flows on the strategy-news dummy with year fixed effects (OLS, SE clustered by firm).
Sample = firm-years 2000+ with RavenPack coverage and non-missing flows (same as strategy_news_flow_means.py).
Usage: python3 strategy_news_flow_table.py [strategy_news_main_v3]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
sys.path.insert(0, str(Path(__file__).parent))
import tex_utils as tu
var = sys.argv[1] if len(sys.argv) > 1 else 'strategy_news_main_v3'
OUT = tu.OUT / 'table/strategy_news'; OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_stata(tu.OUT.parent / 'panel/merged_parent_flow_panel.dta',
                  columns=['company_id', 'year', 'ravenpack_news_count', 'parent_enter', 'parent_exit', 'n_parent', var])
q = d[d.ravenpack_news_count.notna() & (d.year >= 2000) & d.parent_enter.notna() & d.parent_exit.notna()].copy()
q['churn'] = q.parent_enter + q.parent_exit
for a, b in [('enter_share', 'parent_enter'), ('exit_share', 'parent_exit'), ('churn_share', 'churn')]:
    q[a] = q[b] / q.n_parent
cols = [('parent_enter', 'Parents entering', 2), ('parent_exit', 'Parents exiting', 2), ('churn', 'Churn', 2),
        ('enter_share', 'Enter share', 4), ('exit_share', 'Exit share', 4), ('churn_share', 'Churn share', 4)]
rows = []
for y, lab, dec in cols:
    m = smf.ols(f'{y} ~ {var} + C(year)', q).fit(cov_type='cluster', cov_kwds={'groups': q.company_id})
    rows.append(dict(y=y, lab=lab, dec=dec, b=m.params[var], se=m.bse[var], p=m.pvalues[var], N=int(m.nobs), r2=m.rsquared,
                     mean0=q.loc[q[var] == 0, y].mean(), firms=q.company_id.nunique(), treated=int(q[var].sum())))
res = pd.DataFrame(rows); res.to_csv(OUT / f'{var}_flow_reg.csv', index=False); print(res.round(4).to_string())
n = len(cols)
L = [r"\begin{table}[H]", r"\centering", r"\caption{Parent Flows and Mainstream Strategy News}", r"\label{tab:strategy_news_reg}",
     r"{\small OLS with year fixed effects; standard errors clustered by firm}\\[4pt]",
     r"\begin{adjustbox}{max width=\linewidth, max totalheight=0.72\textheight}", rf"\begin{{tabular}}{{l{'c' * n}}}", r"\toprule",
     " & " + " & ".join(f"({i})" for i in range(1, n + 1)) + r" \\",
     " & " + " & ".join(r["lab"] for r in rows) + r" \\", r"\midrule",
     "Strategy news (mainstream media) & " + " & ".join(tu.coef_cell(r['b'], r['p'], r['dec']) for r in rows) + r" \\",
     " & " + " & ".join(f"({r['se']:.{r['dec']}f})" for r in rows) + r" \\",
     "Mean of $y$ without strategy news & " + " & ".join(tu.num(r['mean0'], r['dec']) for r in rows) + r" \\",
     "Observations & " + " & ".join(f"{r['N']:,}" for r in rows) + r" \\",
     "Firm-years with strategy news & " + " & ".join(f"{r['treated']:,}" for r in rows) + r" \\",
     "Firms & " + " & ".join(f"{r['firms']:,}" for r in rows) + r" \\",
     "$R^2$ & " + " & ".join(f"{r['r2']:.4f}" for r in rows) + r" \\", r"\midrule",
     "Year fixed effects & " + " & ".join(["Yes"] * n) + r" \\", r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\\[4pt]",
     r"\begin{minipage}{\linewidth}\footnotesize",
     r"\textit{Notes.} Each column regresses the outcome on a 0/1 indicator for strategy news and year fixed effects, with no other controls. "
     r"Strategy news equals one if the firm-year has at least one RavenPack headline from a mainstream source coded as a strategy shift or "
     r"positioning change. The sample is firm-years from 2000 with RavenPack coverage and non-missing parent flows. "
     r"Parents entering and exiting are counts, churn is entering plus exiting, and shares divide each by $n_{\mathrm{parent}}$ in $t$. "
     r"Standard errors clustered by firm are in parentheses. " + tu.STAR_NOTE,
     r"\end{minipage}", r"\end{table}"]
(OUT / f'{var}_flow_reg.tex').write_text("\n".join(L) + "\n")
