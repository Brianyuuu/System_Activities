"""Build the Overleaf project output/overleaf_item1/ (Item 1 words control):
  Section 1  stacked pre/post DiD, window +-3 (event_study_item1_control/results/stacked_prepost_did.csv)
  Section 2  event-study plots, window +-6 (event_study_item1_control/plots)
Reuses table layout from make_prepost_table.py / build_overleaf.py.
Usage: python3 build_overleaf_item1.py
"""
import re, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import tex_utils as tu

OUT = tu.OUT
SRC = OUT / "event_study_item1_control"
PROJ = OUT.parent.parent / "overleaf_item1"
DESC_SRC = OUT / "descriptive/correct"   # mean_n_parent_event_window.do
EVENTS = tu.MAIN_EVENTS  # six events

NOTE_CTRL = ("All regressions control for the log of the number of words in the firm's Item 1 "
             "(business description) of the 10-K, $\\ln(\\text{Item 1 words})$; firm-years without an Item 1 text drop out.")


def dist_table_fragment():
    df = pd.read_csv(OUT / "table/financial_dist/financial_dist_reghdfe.csv")
    xs = [("dist_top10", "Distance to 10 closest peers, full sample"),
             ("dist_top10_np30", "Distance to 10 closest peers, firms with $n_{\\mathrm{parent}}>30$ in every year "
              "(peers recomputed within this sample)")]
    tex = tu.fin_table(df.assign(spec="base"), xs, {"dist_top10": 4, "dist_top10_np30": 4}, hs=(1, 2))
    tex = tex.replace("Business Positioning and Financial Performance", "Uniqueness and Financial Performance")
    tex = tex.replace("Panel regressions with firm and year fixed effects",
                      "Panel regressions with firm and year fixed effects and the activity-count control")
    fe = "Firm fixed effects & "
    assert tex.count(fe) == 1
    tex = tex.replace(fe, "Activity Count Control & " + " & ".join(["Yes"] * 10) + " \\\\\n" + fe)
    tex = re.sub(r"\\textit\{Notes\.\}.*?\n\\end\{minipage\}", lambda m: DIST_NOTES + "\n\\end{minipage}", tex, flags=re.S, count=1)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "t.tex"; p.write_text(tex)
        return tu.table_fragment(p, "tab:dist_fin", True)


DIST_NOTES = (r"\textit{Notes.} Each cell is a separate regression of the financial ratio in year $t+1$ or $t+2$ "
    r"on a peer-distance measure in year $t$ and the number of distinct parent activities in year $t$ "
    r"($n_{\mathrm{parent}}$), with firm and year fixed effects. Panel A uses all firm-years. Panel B keeps only "
    r"firms whose $n_{\mathrm{parent}}$ exceeds 30 in every year and recomputes each firm-year's 10 closest "
    r"peers within that set of firms. "
    r"Coefficients are raw (ratios in decimals; 0.01 = 1\%). Standard errors clustered by firm are in "
    r"parentheses. One-SD effect is the coefficient times the standard deviation of the distance measure "
    r"in the estimation sample, in percentage points of the ratio. Financial ratios are winsorized at the "
    r"pooled 1st and 99th percentiles; $t+k$ outcomes are missing when year $t+k$ is not observed. "
    + tu.STAR_NOTE)


DID_EVENTS = [("ceo_change_dummy", "CEO Change"), ("ma_acquirer_large_dummy", "Large M\\&A Acquirer"),
              ("shareholder_activism_dummy", "Shareholder Activism"), ("divest_sale", "Divestiture")]


TABLE_EVENTS = DID_EVENTS   # Sections 1-3 cover corporate events only; strategy news is in Section 4


def did_table_tex(df):
    """Table 1: per event two columns, (Yes) with and (No) without ln(Item 1 words) control."""
    nc = 2 * len(TABLE_EVENTS)
    L = [r"\documentclass[border=14pt]{standalone}", r"\begin{document}", r"\begin{minipage}{30cm}",
         r"{\Large\bfseries Stacked Pre/Post Difference-in-Differences Estimates}\\[2pt]",
         r"{\normalsize Event window: $-3$ to $+3$ years; with and without the $\ln$(Item 1 words) control}\\[8pt]",
         rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * nc}}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in TABLE_EVENTS) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(TABLE_EVENTS))),
         " & " + " & ".join(f"({i})" for i in range(1, nc + 1)) + r" \\", r"\midrule"]
    cols = [(e, ic) for e, _ in TABLE_EVENTS for ic in (1, 0)]
    for k, (y, ylab, d) in enumerate(tu.OUTCOMES):
        rows = [df[(df.event_var == e) & (df.item1_ctrl == ic) & (df.yvar == y)].iloc[0] for e, ic in cols]
        if k > 0:
            L.append(r"\addlinespace[4pt]")
        L.append(rf"\multicolumn{{{nc + 1}}}{{l}}{{\textit{{Panel {chr(65 + k)}. Dependent variable: {ylab}}}}} \\[2pt]")
        L.append("Post $\\times$ treated & " + " & ".join(tu.coef_cell(r.b, r.p, d) for r in rows) + r" \\")
        L.append(" & " + " & ".join(f"({abs(r.se):.{d}f})" for r in rows) + r" \\")
        L.append("Pre-event treated mean & " + " & ".join(tu.num(r.pre_mean_treated, d) for r in rows) + r" \\")
        L.append("Observations & " + " & ".join(f"{int(r.N):,}" for r in rows) + r" \\")
        L.append("Treated event-year observations & " + " & ".join(f"{int(r.n_events):,}" for r in rows) + r" \\")
        L.append("Within $R^2$ & " + " & ".join(f"{r.r2_within:.4f}" for r in rows) + r" \\")
        if k < len(tu.OUTCOMES) - 1:
            L.append(r"\cmidrule(l){1-" + str(nc + 1) + "}")
    L += [r"\midrule",
          "Item 1 Words Control & " + " & ".join("Yes" if ic else "No" for _, ic in cols) + r" \\",
          "Firm $\\times$ cohort fixed effects & " + " & ".join(["Yes"] * nc) + r" \\",
          "Year $\\times$ cohort fixed effects & " + " & ".join(["Yes"] * nc) + r" \\",
          "Firm clusters (Panel A) & " + " & ".join(
              f"{int(df[(df.event_var == e) & (df.item1_ctrl == ic) & (df.yvar == 'n_parent')].iloc[0].n_firms):,}"
              for e, ic in cols) + r" \\",
          r"\bottomrule", r"\end{tabular*}", r"\\[6pt]", r"\begin{minipage}{\linewidth}\small",
          r"\textit{Notes.} " + DID_NOTES + " " + tu.STAR_NOTE, r"\end{minipage}", r"\end{minipage}", r"\end{document}"]
    return "\n".join(L) + "\n"


DID_NOTES = (tu.common_notes("$w=3$", "Control firm-years come from never-event firms, matched by calendar year.")
             + " For each event, the first column adds $\\ln(\\text{Item 1 words})$ (log of the word count of the "
             "firm's Item 1) as a control (firm-years without an Item 1 text drop out) and the second column does not.")


def main():
    for d in ("tables", "figures/event_study"):
        (PROJ / d).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC / "results/stacked_prepost_did_win3.csv")
    assert (df.window == 3).all()
    tex = did_table_tex(df)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "t.tex"; p.write_text(tex)
        (PROJ / "tables/did_main_win3_item1.tex").write_text(
            tu.table_fragment(p, "tab:did_item1", True))
    (PROJ / "figures/strategy_news").mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT / "descriptive/strategy_news_main_v3_flow_means.png", PROJ / "figures/strategy_news")
    (PROJ / "figures/strategy_news/strategy_news_flow_means.png").unlink(missing_ok=True)
    shutil.copy(OUT / "table/strategy_news/strategy_news_main_v3_flow_reg.tex", PROJ / "tables/strategy_news_flow_reg.tex")
    (PROJ / "tables/financial_dist.tex").write_text(dist_table_fragment())
    # Activities Network section: v4 (label prompt) only; text = fit/full_mapping/paper/network_section_v4.tex
    shutil.rmtree(PROJ / "figures/network/v2", ignore_errors=True)
    (PROJ / "figures/network/v4").mkdir(parents=True, exist_ok=True)
    for p in (tu.NET / "v4_w100/paper").glob("*.png"):
        shutil.copy(p, PROJ / "figures/network/v4")
    (PROJ / "sections").mkdir(exist_ok=True)
    shutil.copy(tu.NET / "paper/network_section_v4.tex", PROJ / "sections/network.tex")
    # First page: pipeline overview; text = full_run/status/intro_pipeline.tex (mirrors intro_pipeline.md)
    shutil.copy(PROJ.parent / "status/intro_pipeline.tex", PROJ / "sections/pipeline.tex")
    (PROJ / "figures/events").mkdir(parents=True, exist_ok=True)
    for f in ("covid", "llm", "gov_support"):   # Section 6: one figure per shock (theme_strict/codes/plot_themes.py)
        shutil.copy(PROJ.parent / f"theme_strict/plot/theme_strict_{f}.png", PROJ / "figures/events")
    (PROJ / "figures/events/theme_strict_all_panels.png").unlink(missing_ok=True)
    (PROJ / "figures/descriptive").mkdir(parents=True, exist_ok=True)
    cells = []
    for i, (e, lab) in enumerate(EVENTS):
        shutil.copy(DESC_SRC / f"mean_n_parent_{e}_treated.png", PROJ / "figures/descriptive")
        cells.append("\\begin{minipage}{0.32\\textwidth}\\centering\n"
                     f"  \\includegraphics[width=\\linewidth]{{descriptive/mean_n_parent_{e}_treated.png}}\n"
                     f"  {{\\small ({chr(97 + i)}) {lab}}}\n\\end{{minipage}}")
    desc = (cells[0] + "\\hfill\n" + cells[1] + "\\hfill\n" + cells[2] + "\n\n\\vspace{6pt}\n"
            + cells[3] + "\\hfill\n" + cells[4] + "\\hfill\n" + cells[5])
    figs = ""
    for e, lab in DID_EVENTS:   # one figure per event in Table 1
        shutil.copy(SRC / f"plots/es_{e}_flows_combined.png", PROJ / "figures/event_study")
        figs += tu.figure(f"event_study/es_{e}_flows_combined.png",
                          f"Event study: {lab}, with $\\ln$(Item 1 words) control.", f"fig:es_{e}")
    main = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\usepackage{{adjustbox}}
\usepackage{{amsmath}}
\usepackage{{lmodern}}
\usepackage[T1]{{fontenc}}
\IfFileExists{{pdflscape.sty}}{{\usepackage{{pdflscape}}}}{{\usepackage{{lscape}}}}
\usepackage{{hyperref}}
\graphicspath{{{{figures/}}}}

\title{{Corporate Events and Business Positioning, Controlling for Item 1 Length}}
\author{{}}
\date{{\today}}

\begin{{document}}
\maketitle

\input{{sections/pipeline}}

\clearpage
\noindent Business positioning is measured by $n_{{\mathrm{{parent}}}}$, the number of distinct parent
activities a firm reports in year $t$. Parent flows are \emph{{parents entering}} (parents in $t$ not
in $t-1$) and \emph{{parents exiting}} (parents in $t-1$ not in $t$); flows are missing in a firm's
first observed year and when year $t-1$ is not observed. Enter and exit shares divide the flow by
$n_{{\mathrm{{parent}}}}$ in $t$. The difference-in-differences and event-study regressions add $\ln(\text{{Item 1 words}})$ as a control, since
longer business descriptions mechanically list more activities. The descriptive figures do not use
it; the uniqueness and financial performance section controls for $n_{{\mathrm{{parent}}}}$ instead.

\section{{Descriptive Evidence}}

Figure~\ref{{fig:desc}} plots the raw average of $n_{{\mathrm{{parent}}}}$ for treated firms in event
time $-6$ to $+6$ around each event. Event time $0$ is the event year. No controls or fixed
effects are applied (these figures do not use the Item 1 control).

\begin{{figure}}[H]
\centering
{desc}
\caption{{Average $n_{{\mathrm{{parent}}}}$ of treated firms around the event (raw means).}}
\label{{fig:desc}}
\end{{figure}}

\section{{Corporate Events: Stacked Pre/Post Difference-in-Differences}}

For every event (cohort) $c$ of firm $i$ we build a window from $-3$ to $+3$ years around the
event year, bounded by the firm's neighbouring events, and stack the cohorts. Control firm-years
come from firms that never experience the event, matched to each cohort by calendar year.
Each cell of Table~\ref{{tab:did_item1}} is a separate regression; for every event the first column
includes the Item 1 control and the second omits it:
\[
  y_{{ict}} = \beta \, \mathrm{{Post}}_{{ict}} \times \mathrm{{Treated}}_{{ic}} + \delta \ln(\text{{Item 1 words}}_{{ict}}) + \alpha_{{ic}} + \gamma_{{tc}} + \varepsilon_{{ict}},
\]
with firm $\times$ cohort and year $\times$ cohort fixed effects and standard errors clustered by firm.

\input{{tables/did_main_win3_item1}}

\section{{Event Studies}}

Event studies (one per event in Table~\ref{{tab:did_item1}}) use a $\pm6$-year window with event time $-1$ omitted, the same stacked design and
the same Item 1 control. Bars are 95\% confidence intervals with firm-clustered standard errors;
panel subtitles report the number of treated events and the $p$-values of joint tests that the
pre-event ($-6$ to $-2$) and post-event ($0$ to $+6$) coefficients are zero.

{figs}
\section{{Parent Flows and Strategy News}}

Figure~\ref{{fig:strategy_news}} compares average parent flows in firm-years with and without strategy
news. Strategy news equals one if the firm-year has at least one headline from a mainstream source
(Bloomberg, \textit{{Wall Street Journal}}/Dow Jones, \textit{{New York Times}}, \textit{{Financial Times}}, Reuters,
AP, CNBC, Forbes, Fortune, and similar outlets) in RavenPack that an LLM (Gemini 3.8 Flash) codes as the
firm itself changing its strategy or market positioning; renames of subsidiaries, units and products,
brand or product launches, marketing campaigns, restructuring and asset swaps are excluded. The sample is
the firm-years from 2000 with non-missing $n_{{\mathrm{{parent}}}}$ and RavenPack news coverage. Parents entering
and exiting are counts, churn is entering plus exiting, and the shares divide each by $n_{{\mathrm{{parent}}}}$ in $t$;
flows are missing in a firm's first observed year and when year $t-1$ is not observed. Bars are group
means and whiskers are 95\% confidence intervals with standard errors clustered by firm. No controls or
fixed effects are applied in the figure.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{strategy_news/strategy_news_main_v3_flow_means.png}}
\caption{{Average parent flows by mainstream strategy news.}}
\label{{fig:strategy_news}}
\end{{figure}}

Table~\ref{{tab:strategy_news_reg}} regresses each outcome on the strategy-news indicator and year fixed
effects, with standard errors clustered by firm.

\input{{tables/strategy_news_flow_reg}}

\section{{Uniqueness and Financial Performance}}

Table~\ref{{tab:dist_fin}} relates financial ratios in years $t+1$ and $t+2$ to how far a firm's
activity set lies from its closest peers in the same year. Each firm-year is represented by the sum of the
Gemini embeddings of its parent activities (centered and weighted by $\sqrt{{\text{{idf}}}}$), normalized to unit
length; the distance between two firm-years is one minus their cosine similarity, and the uniqueness measure
is the average distance to the firm's 10 closest peers in the same year (larger values mean a more
distinctive activity set). Panel A uses the full sample. Firm-years with very few parent activities, often
the result of incomplete Item 1 extraction, are noisy and produce spuriously large distances; Panel B
therefore keeps the 2{{,}}363 firms (of 2{{,}}494) whose $n_{{\mathrm{{parent}}}}$ exceeds 30 in every year and
recomputes the 10 closest peers within this set. The regressions are plain
firm-year panel regressions (no stacking) with firm and year fixed effects, controlling for
the number of parent activities $n_{{\mathrm{{parent}}}}$ in year $t$; standard errors are clustered by firm.

\input{{tables/financial_dist}}

\section{{Sectoral Shocks}}

Figures~\ref{{fig:theme_covid}}--\ref{{fig:theme_gov}} track business activities tied to three identifiable shocks. The themes are
narrowly defined so that their movements are not driven by changes in 10-K disclosure rules (Item 1A risk
factors leaving Item 1 in 2005, the human-capital disclosure requirement of Regulation S-K Item 101(c) in late
2020, and Item 1C cybersecurity leaving Item 1 in 2023). \emph{{COVID-19}} covers 33 hand-picked
parents (remote and hybrid work, health screenings, hygiene and disinfection, contactless service, curbside
pickup, virtual meetings, COVID-19 task forces, quarantine and pandemic sick leave, vaccination, contact
tracing, and similar); human-resources, DEI and generic occupational health-and-safety parents are excluded
because their 2020 jump coincides with the human-capital rule. \emph{{LLM / generative AI}} is measured at the phrase
level: a parent counts when at least one of the firm's phrases under it mentions generative AI, ChatGPT/GPT,
large language models, OpenAI, foundation models, agentic AI or AI agents, copilots, or retrieval-augmented
generation. \emph{{Government guarantee / liquidity support}} covers four parents: participation in government liquidity
programs, the FDIC transaction account guarantee program, guarantee and guaranty schemes, and access to the
discount window. The outcome is the average number of distinct theme parents per firm-year (firms without a hit
count as zero), for all firms and for the most exposed industries (health care providers, travel and leisure,
retailers, and drug and grocery stores for COVID-19; software and computer services for LLM; banks for government
support). The calendar year is the year of the fiscal-year-end date. Shaded bands mark 2020--2022, 2023--2025 and
2008--2009. Each figure has its own vertical axis.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\textwidth]{{events/theme_strict_covid.png}}
\caption{{COVID-19 parents per firm-year: all firms versus health care providers, travel and leisure, retailers, and drug and grocery stores, 1993--2025. Shaded: 2020--2022.}}
\label{{fig:theme_covid}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\textwidth]{{events/theme_strict_llm.png}}
\caption{{LLM / generative-AI parents per firm-year: all firms versus software and computer services, 1993--2025. Shaded: 2023--2025.}}
\label{{fig:theme_llm}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\textwidth]{{events/theme_strict_gov_support.png}}
\caption{{Government guarantee / liquidity-support parents per firm-year: all firms versus banks, 1993--2025. Shaded: 2008--2009.}}
\label{{fig:theme_gov}}
\end{{figure}}

\clearpage
\input{{sections/network}}

\end{{document}}
"""
    (PROJ / "main.tex").write_text(main)
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={t}", "main.tex"],
                       cwd=PROJ, check=True, stdout=subprocess.DEVNULL)
        shutil.copy(Path(t) / "main.pdf", PROJ / "preview.pdf")
    zp = PROJ / "overleaf_project.zip"; zp.unlink(missing_ok=True)
    subprocess.run(["zip", "-rq", zp.name, "main.tex", "tables", "figures", "sections", "-x", "*.DS_Store"], cwd=PROJ, check=True)
    print("wrote", PROJ)


if __name__ == "__main__":
    main()
