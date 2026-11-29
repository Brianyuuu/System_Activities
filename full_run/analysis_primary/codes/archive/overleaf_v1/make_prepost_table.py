"""Build LaTeX regression tables (booktabs style, same layout as
output/event_study_regressions.png) from the stacked pre/post DiD results
written by stacked_prepost_did.do, then compile them to PDF and PNG.

Usage:
  python3 make_prepost_table.py [3] [6]   six main events, one table per window
                                          (reads/writes output/table/did/)
  python3 make_prepost_table.py events <w> <ev1> [ev2 ...]   generic (run_bad_news_events.do):
                                          <var>_top<k> / <var>_bottom<k>, clean controls
                                          -> output/<source>/did/prepost_did_table_<source>_<top|bottom><k>_win<w>.*
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

OUT = Path("/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output")

MAIN_EVENTS = [
    ("ceo_change_dummy", "CEO Change"),
    ("ma_acquirer_dummy", "M\\&A Acquirer"),
    ("ma_acquirer_large_dummy", "Large M\\&A Acquirer"),
    ("shareholder_activism_dummy", "Shareholder Activism"),
    ("divest_sale", "Divestiture"),
    ("divest_sale_large", "Large Divestiture"),
]
REPRISK_VARS = [
    ("reprisk_rri_mean", "RRI mean"),
    ("reprisk_rri_max", "RRI max"),
    ("reprisk_e_count", "E incidents"),
    ("reprisk_s_count", "S incidents"),
    ("reprisk_g_count", "G incidents"),
    ("reprisk_high_severity_count", "High-severity incidents"),
]
OUTCOMES = [
    ("n_parent", "$n_{\\mathrm{parent}}$", 3),
    ("parent_enter", "Parents entering", 3),
    ("parent_exit", "Parents exiting", 3),
    ("entry_share", "Enter share (enter / $n_{\\mathrm{parent}}$)", 4),
    ("exit_share", "Exit share (exit / $n_{\\mathrm{parent}}$)", 4),
]
STAR_NOTE = r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$."


def num(x, d):
    s = f"{abs(x):,.{d}f}"
    return f"$-${s}" if x < 0 and float(s.replace(",", "")) != 0 else s


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def coef_cell(b, p, d):
    st = stars(p)
    return num(b, d) + (f"$^{{{st}}}$" if st else "")


def build_tex(columns, title, subtitle, notes):
    """columns: list of (header_lines, df) where df has one row per yvar."""
    ncol = len(columns)
    nhead = max(len(h) for h, _ in columns)
    width = max(16, 4.2 * ncol + 7)
    L = [
        r"\documentclass[border=14pt]{standalone}",
        r"\usepackage{booktabs}",
        r"\usepackage{lmodern}",
        r"\usepackage[T1]{fontenc}",
        r"\begin{document}",
        rf"\begin{{minipage}}{{{width:.1f}cm}}",
        r"\centering",
        rf"{{\Large\bfseries {title}}}\\[2pt]",
        rf"{{\normalsize {subtitle}}}\\[8pt]",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * ncol}}}",
        r"\toprule",
        " & " + " & ".join(f"({i})" for i in range(1, ncol + 1)) + r" \\",
    ]
    for k in range(nhead):
        L.append(" & " + " & ".join(h[k] if k < len(h) else "" for h, _ in columns) + r" \\")
    L.append(r"\midrule")

    for k, (y, ylab, d) in enumerate(OUTCOMES):
        rows = [df.set_index("yvar").loc[y] for _, df in columns]
        if k > 0:
            L.append(r"\addlinespace[4pt]")
        L.append(rf"\multicolumn{{{ncol + 1}}}{{l}}{{\textit{{Panel {chr(65 + k)}. Dependent variable: {ylab}}}}} \\[2pt]")
        L.append("Post $\\times$ treated & " + " & ".join(coef_cell(r.b, r.p, d) for r in rows) + r" \\")
        L.append(" & " + " & ".join(f"({abs(r.se):.{d}f})" for r in rows) + r" \\")
        L.append("Pre-event treated mean & " + " & ".join(num(r.pre_mean_treated, d) for r in rows) + r" \\")
        L.append("Observations & " + " & ".join(f"{int(r.N):,}" for r in rows) + r" \\")
        L.append("Treated event-year observations & " + " & ".join(f"{int(r.n_events):,}" for r in rows) + r" \\")
        L.append("Within $R^2$ & " + " & ".join(f"{r.r2_within:.4f}" for r in rows) + r" \\")
        if k < len(OUTCOMES) - 1:
            L.append(r"\cmidrule(l){1-" + str(ncol + 1) + "}")

    L.append(r"\midrule")
    L.append("Firm $\\times$ cohort fixed effects & " + " & ".join(["Yes"] * ncol) + r" \\")
    L.append("Year $\\times$ cohort fixed effects & " + " & ".join(["Yes"] * ncol) + r" \\")
    L.append("Firm clusters (Panel A) & " + " & ".join(
        f"{int(df.set_index('yvar').loc['n_parent'].n_firms):,}" for _, df in columns) + r" \\")
    L += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\\[6pt]",
        r"\begin{minipage}{\linewidth}\small",
        rf"\textit{{Notes.}} {notes} {STAR_NOTE}",
        r"\end{minipage}",
        r"\end{minipage}",
        r"\end{document}",
    ]
    return "\n".join(L) + "\n"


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


CLEAN_TEXT = ("Control firm-years come from any firm with no event within the cohort window "
              "(clean controls), matched by calendar year.")


def compile_tex(tex_text, base_path):
    base_path.parent.mkdir(parents=True, exist_ok=True)
    tex = base_path.with_suffix(".tex")
    tex.write_text(tex_text)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", tmp, str(tex)],
            check=True, stdout=subprocess.DEVNULL,
        )
        pdf = base_path.with_suffix(".pdf")
        pdf.write_bytes((Path(tmp) / tex.with_suffix(".pdf").name).read_bytes())
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(pdf), str(base_path)], check=True)
    print("wrote", tex, pdf, base_path.with_suffix(".png"))


def prepost_csv(folder, win, event=None, clean=False):
    name = "stacked_prepost_did" + ("" if win == 6 else f"_win{win}")
    if event:
        name += f"_{event}"
    if clean:
        name += "_clean"
    df = pd.read_csv(folder / f"{name}.csv")
    assert (df.window == win).all(), name
    return df


def main_tables(wins):
    for win in wins:
        df = prepost_csv(OUT / "table" / "did", win)
        cols = [([lab], df[df.event_var == e]) for e, lab in MAIN_EVENTS]
        notes = common_notes(f"$w={win}$", "Control firm-years come from never-event firms, matched by calendar year.")
        compile_tex(build_tex(cols, "Stacked Pre/Post Difference-in-Differences Estimates",
                              f"Event window: $-{win}$ to $+{win}$ years", notes),
                    OUT / "table" / "did" / f"prepost_did_table_win{win}")


VAR_LABELS = dict(REPRISK_VARS) | {"ravenpack_css_mean": "RavenPack css mean"}


def events_table(win, events):
    """Generic table (run_bad_news_events.do): events named <var>_top<k> / <var>_bottom<k>,
    clean controls; one column per event, written next to the first event's CSVs."""
    import re
    cols, defs = [], []
    for ev in events:
        m = re.fullmatch(r"(.+)_(top|bottom)(\d+)", ev)
        var, side, pct = m.group(1), m.group(2), int(m.group(3))
        src = "ravenpack" if var.startswith("ravenpack_") else "reprisk" if var.startswith("reprisk_") else "other"
        cols.append(([VAR_LABELS.get(var, var.replace("_", "\\_")), f"{side.title()} {pct}\\%"],
                     prepost_csv(OUT / src / "did", win, ev, clean=True)))
        defs.append((src, side, pct))
    src, side, pct = defs[0]
    sides = {s for _, s, _ in defs}
    rule = ("at or above the firm's own $(100-k)$th percentile across its years and strictly positive (top $k$\\%)"
            if sides == {"top"} else
            "at or below the firm's own $k$th percentile across its years (bottom $k$\\%)"
            if sides == {"bottom"} else
            "in the firm's own top $k$\\% (and strictly positive) or bottom $k$\\%, as given in the column header")
    notes = (f"Event: a firm-year in which the variable named in the column header is {rule}. "
             + common_notes(f"$w={win}$", CLEAN_TEXT))
    compile_tex(build_tex(cols, "Firm-Relative Bad-News Years: Stacked Pre/Post Estimates",
                          f"Event window: $-{win}$ to $+{win}$ years; clean controls", notes),
                OUT / src / "did" / f"prepost_did_table_{src}_{side}{pct}_win{win}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["events"]:
        events_table(int(args[1]), args[2:])
    else:
        main_tables([int(w) for w in args] or [3, 6])
