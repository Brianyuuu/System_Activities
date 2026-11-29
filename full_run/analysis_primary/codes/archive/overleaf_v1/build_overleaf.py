"""Build the Overleaf project in output/overleaf/ (main.tex, tables/, figures/)
and zip it to output/overleaf/overleaf_project.zip.

  1. Descriptive      raw mean n_parent of treated firms (descriptive/correct)
  2. Pre/post DiD     main events, window +-3 (table/did/prepost_did_table_win3.tex)
  3. ESG / news risk  RepRisk top-10% and RavenPack bottom-10% years, clean controls:
                      DiD tables (+-3) and event-study plots (+-6)
  4. Financial        financial_positioning_table.tex
  5. Activities net.  fit/full_mapping/paper/network_section.tex + {v2,v4}_w100/paper/*.png

Tables are re-typeset as LaTeX table floats from the standalone .tex files that
make_prepost_table.py / make_financial_table.py write (not pasted as images).

Usage: python3 build_overleaf.py      (re-run after any table / plot update)
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

OUT = Path("/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output")
PROJ = OUT.parent.parent / "overleaf"
NET = Path("/Users/brian/Dropbox/Wharton/SystemAct/full_run/fit/full_mapping")   # section 5 source (activities network)

MAIN_EVENTS = [
    ("ceo_change_dummy", "CEO change"),
    ("ma_acquirer_dummy", "M\\&A acquirer"),
    ("ma_acquirer_large_dummy", "Large M\\&A acquirer"),
    ("shareholder_activism_dummy", "Shareholder activism"),
    ("divest_sale", "Divestiture"),
    ("divest_sale_large", "Large divestiture"),
]
REPRISK = [
    ("reprisk_rri_mean", "RRI mean"),
    ("reprisk_rri_max", "RRI max"),
    ("reprisk_e_count", "E incidents"),
    ("reprisk_s_count", "S incidents"),
    ("reprisk_g_count", "G incidents"),
    ("reprisk_high_severity_count", "High-severity incidents"),
]

TABLES = {  # fragment name -> (source standalone .tex, label, landscape)
    "did_main_win3": (OUT / "table/did/prepost_did_table_win3.tex", "tab:did_main", False),
    "did_reprisk_top10_win3": (OUT / "reprisk/did/prepost_did_table_reprisk_top10_win3.tex", "tab:did_reprisk", False),
    "did_ravenpack_bottom10_win3": (OUT / "ravenpack/did/prepost_did_table_ravenpack_bottom10_win3.tex", "tab:did_ravenpack", False),
    "financial": (OUT / "finance/financial_positioning_table.tex", "tab:financial", True),
}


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


def copy_figures():
    fig = PROJ / "figures"
    (fig / "descriptive").mkdir(parents=True, exist_ok=True)
    (fig / "esg").mkdir(parents=True, exist_ok=True)
    for e, _ in MAIN_EVENTS:
        shutil.copy(OUT / f"descriptive/correct/mean_n_parent_{e}_treated.png", fig / "descriptive")
    for v, _ in REPRISK:
        shutil.copy(OUT / f"reprisk/event_study/es_{v}_top10_flows_combined_clean.png", fig / "esg")
    shutil.copy(OUT / "ravenpack/event_study/es_ravenpack_css_mean_bottom10_flows_combined_clean.png", fig / "esg")
    for v in ("v2", "v4"):                     # section 5 panels
        (fig / "network" / v).mkdir(parents=True, exist_ok=True)
        for p in (NET / f"{v}_w100/paper").glob("*.png"):
            shutil.copy(p, fig / "network" / v)
    (PROJ / "sections").mkdir(exist_ok=True)
    shutil.copy(NET / "paper/network_section.tex", PROJ / "sections/network.tex")


def main_tex():
    desc_cells = []
    for i, (e, lab) in enumerate(MAIN_EVENTS):
        desc_cells.append(
            "\\begin{minipage}{0.32\\textwidth}\\centering\n"
            f"  \\includegraphics[width=\\linewidth]{{descriptive/mean_n_parent_{e}_treated.png}}\n"
            f"  {{\\small ({chr(97 + i)}) {lab}}}\n\\end{{minipage}}"
        )
    desc = (desc_cells[0] + "\\hfill\n" + desc_cells[1] + "\\hfill\n" + desc_cells[2]
            + "\n\n\\vspace{6pt}\n" + desc_cells[3] + "\\hfill\n" + desc_cells[4] + "\\hfill\n" + desc_cells[5])
    rr_figs = "".join(
        figure(f"esg/es_{v}_top10_flows_combined_clean.png", f"RepRisk: {lab}, firm's top 10\\% years.", f"fig:es_{v}")
        for v, lab in REPRISK)
    rp_fig = figure("esg/es_ravenpack_css_mean_bottom10_flows_combined_clean.png",
                    "RavenPack: composite sentiment (\\texttt{css\\_mean}), firm's bottom 10\\% years.",
                    "fig:es_ravenpack")

    return rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\IfFileExists{{pdflscape.sty}}{{\usepackage{{pdflscape}}}}{{\usepackage{{lscape}}}}   % pdflscape (Overleaf) shows landscape pages upright
\usepackage{{adjustbox}}
\usepackage{{lmodern}}
\usepackage[T1]{{fontenc}}
\usepackage{{hyperref}}
\graphicspath{{{{figures/}}}}

\title{{Corporate Events, ESG and News Risk, and Business Positioning}}
\author{{}}
\date{{\today}}

\begin{{document}}
\maketitle

\noindent Business positioning is measured by $n_{{\mathrm{{parent}}}}$, the number of distinct parent
activities a firm reports in year $t$. Parent flows are \emph{{parents entering}} (parents in $t$ not
in $t-1$) and \emph{{parents exiting}} (parents in $t-1$ not in $t$); flows are missing in a firm's
first observed year and when year $t-1$ is not observed. Enter and exit shares divide the flow by
$n_{{\mathrm{{parent}}}}$ in $t$.

%======================================================================
\section{{Descriptive Evidence}}
%======================================================================

Figure~\ref{{fig:desc}} plots the raw average of $n_{{\mathrm{{parent}}}}$ for treated firms in event
time $-6$ to $+6$ around each event. Event time $0$ is the event year. No controls or fixed
effects are applied.

\begin{{figure}}[H]
\centering
{desc}
\caption{{Average $n_{{\mathrm{{parent}}}}$ of treated firms around the event (raw means).}}
\label{{fig:desc}}
\end{{figure}}

%======================================================================
\section{{Corporate Events: Stacked Pre/Post Difference-in-Differences}}
%======================================================================

For every event (cohort) $c$ of firm $i$ we build a window from $-3$ to $+3$ years around the
event year, bounded by the firm's neighbouring events, and stack the cohorts. Control firm-years
come from firms that never experience the event and are matched to each cohort by calendar year.
Each cell of Table~\ref{{tab:did_main}} is a separate regression
\[
  y_{{ict}} = \beta \, \mathrm{{Post}}_{{ict}} \times \mathrm{{Treated}}_{{ic}} + \alpha_{{ic}} + \gamma_{{tc}} + \varepsilon_{{ict}},
\]
where Post $\times$ Treated equals one for the treated firm in event years $0$ to $+3$, with
firm $\times$ cohort and year $\times$ cohort fixed effects and standard errors clustered by firm.

\input{{tables/did_main_win3}}

%======================================================================
\section{{ESG and News Risk: RepRisk and RavenPack}}
%======================================================================

Events are firm-relative ``bad-news'' years. For RepRisk, an event is a firm-year in which the
variable is at or above the firm's own 90th percentile across its years and strictly positive
(the firm's top 10\%). For RavenPack, an event is a firm-year in which composite sentiment
(\texttt{{css\_mean}}) is at or below the firm's own 10th percentile (bottom 10\%). Because almost
every covered firm has such years, controls are \emph{{clean controls}}: firm-years of any firm
with no event inside the cohort window, matched by calendar year. The pre/post DiD uses a
$\pm3$-year window (Tables~\ref{{tab:did_reprisk}} and~\ref{{tab:did_ravenpack}}). The event studies
use a $\pm6$-year window with event time $-1$ omitted; bars are 95\% confidence intervals with
firm-clustered standard errors, and panel subtitles report the number of treated events and the
$p$-values of joint tests that the pre-event ($-6$ to $-2$) and post-event ($0$ to $+6$)
coefficients are zero.

\subsection{{RepRisk}}

\input{{tables/did_reprisk_top10_win3}}

{rr_figs}
\subsection{{RavenPack}}

\input{{tables/did_ravenpack_bottom10_win3}}

{rp_fig}
%======================================================================
\section{{Business Positioning and Financial Performance}}
%======================================================================

Table~\ref{{tab:financial}} relates financial ratios in year $t$ and $t+1$ to positioning in year
$t$ in plain firm-year panel regressions (no stacking) with firm and year fixed effects and no
other controls. The table reports raw coefficients; the row ``One-SD effect''
rescales each coefficient to a one-standard-deviation increase in the positioning variable, in
percentage points.

\input{{tables/financial}}

\clearpage
\input{{sections/network}}

\end{{document}}
"""


def main():
    PROJ.mkdir(parents=True, exist_ok=True)
    copy_figures()
    tdir = PROJ / "tables"
    tdir.mkdir(exist_ok=True)
    for name, (src, label, land) in TABLES.items():
        (tdir / f"{name}.tex").write_text(table_fragment(src, label, land))
    (PROJ / "main.tex").write_text(main_tex())

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                        f"-outdir={tmp}", "main.tex"], cwd=PROJ, check=True, stdout=subprocess.DEVNULL)
        shutil.copy(Path(tmp) / "main.pdf", PROJ / "preview.pdf")

    zp = PROJ / "overleaf_project.zip"
    zp.unlink(missing_ok=True)
    subprocess.run(["zip", "-rq", zp.name, "main.tex", "tables", "figures/descriptive", "figures/esg", "sections", "figures/network", "-x", "*.DS_Store"],
                   cwd=PROJ, check=True)
    print("wrote", PROJ / "main.tex", zp, PROJ / "preview.pdf")


if __name__ == "__main__":
    main()
