"""Shared LaTeX helpers for the overleaf_item1 build (build_overleaf_item1.py, strategy_news_flow_table.py).
Extracted verbatim from the archived make_prepost_table.py, build_overleaf.py and make_financial_table.py
(codes/archive/overleaf_v1/); fin_table = make_financial_table.build with XS/DEC passed as arguments."""
import re
from pathlib import Path

OUT = Path("/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output")

MAIN_EVENTS = [
    ("ceo_change_dummy", "CEO Change"),
    ("ma_acquirer_dummy", "M\\&A Acquirer"),
    ("ma_acquirer_large_dummy", "Large M\\&A Acquirer"),
    ("shareholder_activism_dummy", "Shareholder Activism"),
    ("divest_sale", "Divestiture"),
    ("divest_sale_large", "Large Divestiture"),
]

OUTCOMES = [
    ("n_parent", "$n_{\\mathrm{parent}}$", 3),
    ("parent_enter", "Parents entering", 3),
    ("parent_exit", "Parents exiting", 3),
    ("entry_share", "Enter share (enter / $n_{\\mathrm{parent}}$)", 4),
    ("exit_share", "Exit share (exit / $n_{\\mathrm{parent}}$)", 4),
]

STAR_NOTE = r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$."

YS = [("roa", "ROA"), ("roic", "ROIC"), ("operating_margin", "Operating margin"),
      ("net_margin", "Net margin"), ("sales_growth", "Sales growth")]

NET = Path("/Users/brian/Dropbox/Wharton/SystemAct/full_run/fit/full_mapping")   # section 5 source (activities network)


def num(x, d):
    s = f"{abs(x):,.{d}f}"
    return f"$-${s}" if x < 0 and float(s.replace(",", "")) != 0 else s


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def coef_cell(b, p, d):
    st = stars(p)
    return num(b, d) + (f"$^{{{st}}}$" if st else "")


def common_notes(win_text, ctrl_text):
    return (
        "Each cell is a separate stacked regression of the dependent variable on Post $\\times$ treated, "
        "which equals one for treated firm-years in event years $0$ to $+w$ and zero otherwise; the "
        f"pre-period is event years $-w$ to $-1$ ({win_text}). Stacked cohort windows span $-w$ to $+w$ "
        f"years and are bounded by the firm's neighbouring events. {ctrl_text} Firm-clustered standard "
        "errors are in parentheses. Flow outcomes (Panels B--E) are missing in a firm's first observed "
        "year and when the prior year is not observed. Pre-event treated mean is the mean of the "
        "dependent variable for treated firms in event years $-w$ to $-1$."
    )


def table_fragment(src, label, landscape):
    s = src.read_text()
    title = re.search(r"\{\\Large\\bfseries (.*?)\}\\\\", s).group(1)
    subtitle = re.search(r"\{\\normalsize (.*?)\}\\\\\[8pt\]", s).group(1)
    body = s[s.index(r"\begin{tabular*}"): s.index(r"\end{tabular*}") + len(r"\end{tabular*}")]
    body = re.sub(r"\\begin\{tabular\*\}\{\\linewidth\}\{@\{\\extracolsep\{\\fill\}\}(l c*|l[c]+)\}",
                  r"\\begin{tabular}{\1}", body)
    body = body.replace(r"\end{tabular*}", r"\end{tabular}")
    notes = re.search(r"\\textit\{Notes\.\}(.*?)\n\\end\{minipage\}", s, re.S).group(1).strip()
    L = []
    if landscape:
        L.append(r"\begin{landscape}")
    L += [
        r"\begin{table}[H]",
        r"\centering",
        rf"\caption{{{title}}}",
        rf"\label{{{label}}}",
        rf"{{\small {subtitle}}}\\[4pt]",
        # shrink to fit the text block; never enlarge
        rf"\begin{{adjustbox}}{{max width=\linewidth, max totalheight={0.62 if landscape else 0.72}\textheight}}",
        body,
        r"\end{adjustbox}",
        r"\\[4pt]",
        r"\begin{minipage}{\linewidth}\footnotesize",
        rf"\textit{{Notes.}} {notes}",
        r"\end{minipage}",
        r"\end{table}",
    ]
    if landscape:
        L.append(r"\end{landscape}")
    return "\n".join(L) + "\n"


def figure(path, caption, label):
    return (
        "\\begin{figure}[H]\n\\centering\n"
        f"\\includegraphics[width=\\textwidth]{{{path}}}\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n"
    )


def fin_table(df, XS, DEC, hs=(0, 1)):
    """Standalone financial regression table (from archived make_financial_table.build); XS = [(xvar, label)], DEC = {xvar: decimals}."""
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
