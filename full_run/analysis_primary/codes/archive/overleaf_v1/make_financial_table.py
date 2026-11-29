"""Regression table (booktabs, same style as make_prepost_table.py) for
financial_positioning_reghdfe.do, spec = base (one positioning variable, no
other controls, firm and year FE, firm-clustered SE).

Cells: raw coefficient b with firm-clustered SE (y in decimals, x in its own
units), plus a "One-SD effect (pp)" row = b * sd_x * 100.

Writes only .tex and .png:
  output/finance/financial_positioning_table.{tex,png}

Usage: python3 make_financial_table.py
"""
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary")
CSV = ROOT / "output" / "table" / "financial" / "financial_positioning_reghdfe.csv"
OUTDIR = ROOT / "output" / "finance"
BASE = OUTDIR / "financial_positioning_table"

YS = [("roa", "ROA"), ("roic", "ROIC"), ("operating_margin", "Operating margin"),
      ("net_margin", "Net margin"), ("sales_growth", "Sales growth")]
XS = [("n_parent", "Total activities ($n_{\\mathrm{parent}}$)"),
      ("parent_enter", "New activities (parents entering)"),
      ("churn_share", "Churn ((enter + exit) / $n_{\\mathrm{parent}}$)")]
DEC = {"n_parent": 6, "parent_enter": 6, "churn_share": 4}  # decimals for raw b / SE
STAR_NOTE = r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$."


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def num(x, d):
    s = f"{abs(x):,.{d}f}"
    return f"$-${s}" if x < 0 and float(s.replace(",", "")) != 0 else s


def build(df, hs=(0, 1)):
    cols = [(y, h) for y, _ in YS for h in hs]
    nc = len(cols)
    L = [
        r"\documentclass[border=14pt]{standalone}",
        r"\usepackage{booktabs}",
        r"\usepackage{lmodern}",
        r"\usepackage[T1]{fontenc}",
        r"\begin{document}",
        r"\begin{minipage}{30cm}",
        r"\centering",
        r"{\Large\bfseries Business Positioning and Financial Performance}\\[2pt]",
        r"{\normalsize Panel regressions with firm and year fixed effects}\\[8pt]",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * nc}}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in YS) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(YS))),
        " & " + " & ".join([f"$t+{h}$" if h else "$t$" for h in hs] * len(YS)) + r" \\",
        " & " + " & ".join(f"({i})" for i in range(1, nc + 1)) + r" \\",
        r"\midrule",
    ]
    for k, (x, xlab) in enumerate(XS):
        rows = [df[(df.yvar == y) & (df.h == h) & (df.xvar == x)].iloc[0] for y, h in cols]
        sd = rows[0].sd_x
        if k > 0:
            L.append(r"\addlinespace[4pt]")
        L.append(rf"\multicolumn{{{nc + 1}}}{{l}}{{\textit{{Panel {chr(65 + k)}. $x$ = {xlab}; one SD $\approx$ {sd:,.{2 if sd < 10 else 0}f}}}}} \\[2pt]")
        d = DEC[x]
        cells = []
        for r in rows:
            st = stars(r.p)
            cells.append(num(r.b, d) + (f"$^{{{st}}}$" if st else ""))
        L.append("Coefficient on $x$ & " + " & ".join(cells) + r" \\")
        L.append(" & " + " & ".join(f"({r.se:.{d}f})" for r in rows) + r" \\")
        L.append("One-SD effect (pp) & " + " & ".join(num(100 * r.b_per_sd, 2) for r in rows) + r" \\")
        L.append("Mean of $y$ (\\%) & " + " & ".join(num(100 * r.ymean, 2) for r in rows) + r" \\")
        L.append("Observations & " + " & ".join(f"{int(r.N):,}" for r in rows) + r" \\")
        L.append("Firms & " + " & ".join(f"{int(r.n_firms):,}" for r in rows) + r" \\")
        L.append("Within $R^2$ & " + " & ".join(f"{r.r2_within:.4f}" for r in rows) + r" \\")
        if k < len(XS) - 1:
            L.append(r"\cmidrule(l){1-" + str(nc + 1) + "}")
    L += [
        r"\midrule",
        "Firm fixed effects & " + " & ".join(["Yes"] * nc) + r" \\",
        "Year fixed effects & " + " & ".join(["Yes"] * nc) + r" \\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\\[6pt]",
        r"\begin{minipage}{\linewidth}\small",
        r"\textit{Notes.} Each cell is a separate regression of the financial ratio in year $t$ or $t+1$ "
        r"on one positioning variable in year $t$, with no other controls and with firm and year fixed "
        r"effects. Coefficients are raw: financial ratios are in decimals (0.01 = 1\%), total and new "
        r"activities are counts of parent activities, and churn is a share. Standard errors clustered by "
        r"firm are in parentheses. One-SD effect is the coefficient times the standard deviation of $x$ in "
        r"the estimation sample, in percentage points of the ratio. Financial ratios are winsorized at "
        r"the pooled 1st and 99th percentiles. New activities and churn are missing in a firm's first "
        r"observed year and when year $t-1$ is not observed; $t+1$ outcomes are missing when year $t+1$ is "
        rf"not observed. {STAR_NOTE}",
        r"\end{minipage}",
        r"\end{minipage}",
        r"\end{document}",
    ]
    return "\n".join(L) + "\n"


def main():
    df = pd.read_csv(CSV)
    df = df[df.spec == "base"]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tex = BASE.with_suffix(".tex")
    tex.write_text(build(df))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        "-output-directory", tmp, str(tex)], check=True, stdout=subprocess.DEVNULL)
        pdf = Path(tmp) / tex.with_suffix(".pdf").name
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(pdf), str(BASE)], check=True)
    print("wrote", tex, BASE.with_suffix(".png"))


if __name__ == "__main__":
    main()
