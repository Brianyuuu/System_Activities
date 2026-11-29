version 14.0
set more off

* Firm-relative "bad news" years (RepRisk, RavenPack or any numeric panel
* variable): stacked event study + stacked pre/post DiD with CLEAN controls
* (other firms' same-calendar-year observations, joined by year, from firms
* with no event inside the cohort window [c - w, c + w]).
*
* Usage:
*   do run_bad_news_events.do "<var1 var2 ...>" [pct] [dir]
*     pct  firm's own top / bottom pct% (default 10)
*     dir  high = top pct% and <var> > 0 (default)
*          low  = bottom pct%            (default for vars containing "css")
*   Examples:
*     do run_bad_news_events.do "reprisk_rri_mean reprisk_rri_max reprisk_e_count reprisk_s_count reprisk_g_count reprisk_high_severity_count"
*     do run_bad_news_events.do ravenpack_css_mean
*
* Event name built per variable: <var>_top<pct> or <var>_bottom<pct>
* (definitions in stacked_event_study_observed_event_year.do).
*
* For each variable:
*   1. stacked event study, window +-6, 5 outcomes, one combined plot + coefficients
*        -> output/<ravenpack|reprisk>/event_study/es_<event>_flows_combined_clean.png
*        -> output/<ravenpack|reprisk>/event_study/event_study_flows_coefs_<event>_clean.csv
*   2. stacked pre/post DiD, window +-3
*        -> output/<ravenpack|reprisk>/did/stacked_prepost_did_win3_<event>_clean.csv
* Then one regression table with all variables as columns:
*        -> output/<source of first var>/did/prepost_did_table_<first event's suffix>_win3.{tex,pdf,png}
*           e.g. prepost_did_table_reprisk_top10_win3, prepost_did_table_ravenpack_bottom10_win3

args vars pct dir
if `"`vars'"' == "" {
    display as error "Pass at least one variable."
    exit 198
}
if "`pct'" == "" local pct 10
confirm integer number `pct'

local codes "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes"

local events
foreach v of local vars {
    local d "`dir'"
    if "`d'" == "" local d = cond(strpos("`v'", "css"), "low", "high")
    if !inlist("`d'", "high", "low") {
        display as error "dir must be high or low."
        exit 198
    }
    local ev = "`v'_" + cond("`d'" == "low", "bottom", "top") + "`pct'"
    local events `events' `ev'
    display as text _n "==== `ev' (clean controls) ===="
    do "`codes'/plot_stacked_flow_event_studies.do" `ev' clean 6
    do "`codes'/stacked_prepost_did.do" 3 `ev' clean
}

* Regression table from the pre/post CSVs.
shell python3 "`codes'/make_prepost_table.py" events 3 `events'
