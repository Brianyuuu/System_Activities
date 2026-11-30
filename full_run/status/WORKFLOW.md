# full_run workflow (overleaf_item1)

Last updated: 2026-11-29. Active report: `full_run/overleaf_item1` (Overleaf Git bridge project
`6b070b35308a539979c095bd`, branch `main`). The older report `full_run/overleaf` is no longer
maintained; its code is in `analysis_primary/codes/archive/overleaf_v1/`.

All paths below are relative to `full_run/` unless absolute. Stata = StataMP
(`/Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do <file>`; Stata 14 SE hangs in batch mode).

## Run order

### 0. Upstream inputs (produced outside `analysis_primary`)

| Input | Producer | Notes |
|---|---|---|
| `analysis_primary/panel/merged_parent_flow_panel.dta` | built by hand in steps, see "Panel history" below | firm-year panel: n_parent, parent flows, events, financials, item1_words, strategy news |
| `analysis_primary/panel/strategy_news/strategy_news_main_v3_firm_year.csv`, `strategy_news_v3_firm_year.csv` | `firm_info/ravenpack_strategy_headlines` (Gemini 3.8 Flash, prompt v3) | input to step 1 |
| `uniq_dist/firm_year_distance_top10_embedding.{csv,dta}` | PARCC `/vast/projects/mtranc/wharton/uniq_dist_20261123`: `s0_hits.py` -> `s1_vectors.py` -> `s3_top10.py` (`run3.sbatch`); local copies in `uniq_dist/code/` | distances use parent-activity embeddings, not Item 1 text; the .dta is a Stata import of the csv (no script) |
| `uniq_dist/firm_year_distance_top10_embedding_np30.csv` | PARCC `uniq_dist/code/s4_top10_np30.py` (`run4.sbatch`) | peers recomputed among firms with n_parent > 30 in every year |
| `theme_strict/plot/theme_strict_{covid,llm,gov_support}.png` (one figure each) | `theme_strict/codes/` (see `theme_strict/README.md`) | Section 6 Sectoral Shocks |
| `fit/full_mapping/v4_w100/paper/*.png`, `fit/full_mapping/paper/network_section_v4.tex` | `fit/full_mapping/code/` v4 pipeline (see `fit/full_mapping/status.md` §0, §6) | Section 7 Activities Network figures and text (v4 only; v2 and older judges are in `fit/full_mapping/archive/`) |

### 1. Panel additions (only when the inputs change)

1. `analysis_primary/codes/add_strategy_news_v3.do` - adds `strategy_news_v3`, `strategy_news_main_v3` to the panel (overwrites the .dta; back it up first).

### 2. Regressions and figures (`analysis_primary/codes/`)

| # | Command | Output | Report |
|---|---|---|---|
| 2.1 | `mean_n_parent_event_window.do <event>` for each of `ceo_change_dummy ma_acquirer_dummy ma_acquirer_large_dummy shareholder_activism_dummy divest_sale divest_sale_large` | `output/descriptive/correct/mean_n_parent_<event>{.csv,_treated.png}` | Sec. 1 Figure 1 |
| 2.2 | `stacked_prepost_did.do 3` | `output/event_study_item1_control/results/stacked_prepost_did_win3.csv` | Sec. 2 Table 1 |
| 2.3 | `plot_stacked_flow_event_studies.do` (default: ceo, ma_acquirer, divest_sale, activism), then `... ma_acquirer_large_dummy` | `output/event_study_item1_control/plots/es_<event>_flows_combined.png` (+ coef CSVs in `results/`) | Sec. 3 Figures |
| 2.4 | `python3 strategy_news_flow_means.py strategy_news_main_v3` (run from `analysis_primary/`) | `output/descriptive/strategy_news_main_v3_flow_means.{png,csv}` | Sec. 4 Figure |
| 2.5 | `python3 strategy_news_flow_table.py strategy_news_main_v3` | `output/table/strategy_news/strategy_news_main_v3_flow_reg.{tex,csv}` | Sec. 4 Table 2 |
| 2.6 | `financial_dist_reghdfe.do` | `output/table/financial_dist/financial_dist_reghdfe.csv` | Sec. 5 Table 3 |

2.2 and 2.3 call `stacked_event_study_observed_event_year.do` (builds the stacked sample; ln(Item 1 words)
control on by default, off when `global ES_ITEM1_CTRL 0`, which 2.1 sets).

### 3. Build the report

`python3 analysis_primary/codes/build_overleaf_item1.py` - writes `overleaf_item1/{main.tex,tables/,figures/,sections/}`,
compiles `preview.pdf`, zips `overleaf_project.zip`. Uses `tex_utils.py` (shared LaTeX helpers) and
`fit/full_mapping/paper/network_section_v4.tex` (Section 7 text).

### 4. Push to Overleaf

Clone/pull the Overleaf repo into a scratch folder first and diff against the local build (other
sessions also push), rsync the local source files over it (exclude preview.pdf, overleaf_project.zip,
LaTeX aux/log files, .DS_Store), commit, `git push ... HEAD:main` (Overleaf rejects `master`).
The Overleaf token lives only in `~/.zshrc` as `OVERLEAF_TOKEN`.

## Report sections -> code

| overleaf_item1 section | Code (step) |
|---|---|
| First page (unnumbered): Measuring Firm Activities from 10-K Filings | `status/intro_pipeline.tex` (text mirrors `status/intro_pipeline.md`; copied to `sections/pipeline.tex` by the build) |
| 1 Descriptive Evidence | 2.1 |
| 2 Stacked DiD, Table 1 (with / without Item 1 control) | 2.2 |
| 3 Event Studies (CEO, large M&A, activism, divestiture) | 2.3 |

Strategy news appears only in Section 4 (correlational: group means and OLS with year FE); Sections 1-3 cover corporate events only (decided 2026-11-29).
| 4 Parent Flows and Strategy News (main v3) | 2.4, 2.5 |
| 5 Uniqueness and Financial Performance, Table 3 (Panel A full, Panel B n_parent > 30) | 0 (uniq_dist), 2.6 |
| 6 Sectoral Shocks | 0 (theme_strict) |
| 7 Activities Network (v4 only) | 0 (`fit/full_mapping`: `paper/network_section_v4.tex`, `v4_w100/paper/`) |

## Folder layout (`analysis_primary/codes/`)

- active code: the files listed above (strategy-news firm-year CSVs live in `analysis_primary/panel/strategy_news/`)
- `archive/overleaf_v1/` - code for the old `full_run/overleaf` report (no-control DiD/event studies,
  RepRisk/RavenPack events, financial-positioning table, its build script). Not maintained.
- `archive/unused/` - superseded or exploratory code (strategy news v1/main, unique_10 test,
  roa_new_activities, by-outcome event-study collector, continuous RavenPack/RepRisk runner whose
  callee no longer exists, early merge notebook); `item1_control_runners/` = old one-off runner do files.

## Panel history (known gaps)

`merged_parent_flow_panel.dta` was first created by `archive/unused/merge_and_run.ipynb`
(company-year parent counts from `matrix/matrix_3.8_refill_v4merge/full_pair.parquet` merged with
`firm_info/panel/firm_year_variable_panel.dta`, 2026-11-17) and then modified in place:
divest v2 merge and flow-missing fix (11/20), item1_chars / item1_words (11/24), strategy news v1 (11/24),
main (11/25), v3 (11/25). Backups of each stage are in `analysis_primary/panel/` and `panel/backups/`.
The divest v2, flow-missing and item1_words steps have no script in this repo.

## Open items

- No script for the panel steps above; rebuilding the panel from scratch is not possible yet.
- Hard-coded `/Users/brian/...` paths in all scripts.
- `analysis_primary/codes/` is not yet committed to GitHub (`Brianyuuu/System_Activities`).
