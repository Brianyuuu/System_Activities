"""Group means of parent flows by strategy news dummy, 95% CI with firm-clustered SE.
Usage: python3 strategy_news_flow_means.py strategy_news|strategy_news_main"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
var = sys.argv[1] if len(sys.argv) > 1 else 'strategy_news'
main = '_main' in var
v3 = var.endswith('_v3')
d = pd.read_stata('panel/merged_parent_flow_panel.dta', columns=['company_id', 'year', 'ravenpack_news_count', 'parent_enter', 'parent_exit', 'n_parent', var])
q = d[d.ravenpack_news_count.notna() & (d.year >= 2000) & d.parent_enter.notna() & d.parent_exit.notna()].copy()
q['churn'] = q.parent_enter + q.parent_exit
for a, b in [('enter_share', 'parent_enter'), ('exit_share', 'parent_exit'), ('churn_share', 'churn')]:
    q[a] = q[b] / q.n_parent
specs = [('parent_enter', 'Parents entering'), ('parent_exit', 'Parents exiting'), ('churn', 'Churn (enter + exit)'),
         ('enter_share', 'Enter share'), ('exit_share', 'Exit share'), ('churn_share', 'Churn share')]
rows = []
for v, _ in specs:
    for g in (0, 1):
        s = q[q[var] == g]; n = len(s); m = s[v].mean()
        e = (s[v] - m).groupby(s.company_id).sum()          # cluster sums of residuals
        se = np.sqrt((e ** 2).sum() * (n / (n - 1)) * (s.company_id.nunique() / (s.company_id.nunique() - 1))) / n
        rows.append(dict(var=v, **{var: g}, mean=m, se=se, lo=m - 1.96 * se, hi=m + 1.96 * se, N=n))
res = pd.DataFrame(rows)
tag = var
res.to_csv(f'output/descriptive/{tag}_flow_means.csv', index=False)
print(res.round(4).to_string())
grey, blue = '#9aa5b1', '#1f5fa6'
lab1 = 'Strategy news\n(mainstream)' if main else 'Strategy news'
fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), dpi=200)
for ax, (v, t) in zip(axs.ravel(), specs):
    r = res[res['var'] == v].set_index(var)
    ax.bar([0, 1], [r['mean'][0], r['mean'][1]], width=0.6, color=[grey, blue], zorder=2)
    ax.errorbar([0, 1], r['mean'], yerr=[r['mean'] - r.lo, r.hi - r['mean']], fmt='none', ecolor='#222', capsize=4, lw=1.2, zorder=3)
    fmt = '{:.1f}' if v in ('parent_enter', 'parent_exit', 'churn') else '{:.3f}'
    for x in (0, 1):
        ax.text(x, r.hi[x] + 0.012 * r.hi.max(), fmt.format(r['mean'][x]), ha='center', va='bottom', fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['No strategy news', lab1], fontsize=8)
    ax.set_title(t, fontsize=10); ax.set_ylim(0, r.hi.max() * 1.2)
    ax.grid(axis='y', color='#e3e3e3', zorder=0); ax.spines[['top', 'right']].set_visible(False)
ttl = 'Parent flows by ' + ('mainstream ' if main else '') + 'strategy news' + (' (v3)' if v3 else '') + ' (firm-years with RavenPack coverage)'
fig.suptitle(ttl, fontsize=12)
fig.text(0.5, 0.01, 'Bars: group means; whiskers: 95% CI with firm-clustered standard errors.', ha='center', fontsize=8, color='#555')
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig(f'output/descriptive/{tag}_flow_means.png')
