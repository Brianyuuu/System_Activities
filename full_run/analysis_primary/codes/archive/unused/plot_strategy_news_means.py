"""Mean parent flows by strategy_news (0/1) among firm-years with ravenpack_news_count and n_parent;
95% CI uses firm-clustered standard errors. Output: output/descriptive/strategy_news_flow_means.{png,csv}"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary"
d = pd.read_stata(f"{R}/panel/merged_parent_flow_panel.dta",
                  columns=["company_id","year","n_parent","parent_enter","parent_exit","ravenpack_news_count","strategy_news"])
d = d[d.n_parent.notna()].sort_values(["company_id","year"]).copy()
prev = d.groupby("company_id").year.shift(1) == d.year - 1
for c in ["parent_enter","parent_exit"]: d.loc[~prev, c] = np.nan
d["churn"] = d.parent_enter + d.parent_exit
for k in ["enter","exit","churn"]: d[f"{k}_share"] = d["parent_enter" if k=="enter" else "parent_exit" if k=="exit" else "churn"] / d.n_parent
d = d[d.ravenpack_news_count.notna()]
V = [("parent_enter","Parents entering"),("parent_exit","Parents exiting"),("churn","Churn (enter + exit)"),
     ("enter_share","Enter share"),("exit_share","Exit share"),("churn_share","Churn share")]
rows = []
for v, _ in V:
    for g in (0, 1):
        s = d[(d.strategy_news == g) & d[v].notna()]
        m = s[v].mean(); n = len(s)
        se = np.sqrt((s.assign(e=s[v]-m).groupby("company_id").e.sum()**2).sum()) / n
        rows.append(dict(var=v, strategy_news=g, mean=m, se=se, lo=m-1.96*se, hi=m+1.96*se, N=n))
r = pd.DataFrame(rows); r.to_csv(f"{R}/output/descriptive/strategy_news_flow_means.csv", index=False)
cols = {0: "#9AA5B1", 1: "#1F5FA8"}
fig, axs = plt.subplots(2, 3, figsize=(11, 6.4))
for ax, (v, lab) in zip(axs.flat, V):
    for g in (0, 1):
        q = r[(r["var"] == v) & (r.strategy_news == g)].iloc[0]
        ax.bar(g, q["mean"], width=0.62, color=cols[g], zorder=2)
        ax.errorbar(g, q["mean"], yerr=1.96*q.se, color="#222", capsize=4, lw=1.3, zorder=3)
        fmt = "{:.3f}" if "share" in v else "{:.1f}"
        ax.text(g, q.hi, fmt.format(q["mean"]), ha="center", va="bottom", fontsize=9, color="#222")
    ax.set_title(lab, fontsize=11); ax.set_xticks([0, 1]); ax.set_xticklabels(["No strategy news", "Strategy news"], fontsize=9)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, r[r["var"] == v].hi.max() * 1.15)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
fig.suptitle("Parent flows by strategy news (firm-years with RavenPack coverage)", fontsize=12)
fig.text(0.5, 0.005, "Bars: group means; whiskers: 95% CI with firm-clustered standard errors.", ha="center", fontsize=8.5, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
fig.savefig(f"{R}/output/descriptive/strategy_news_flow_means.png", dpi=200, facecolor="white")
print(r.round(4).to_string())
