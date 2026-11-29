version 14.0
set more off

* Stacked pre/post difference-in-differences.
* Uses exactly the same stacked sample as stacked_event_study_observed_event_year.do
* (cohort windows of -6..+6 around each event year, bounded by neighbouring
* events; matched never-event control firm-years; same fixed effects), but
* replaces the 12 event-period dummies with a single post indicator:
*   pre  period = event time -win..-1 (same years as the event-study pre periods + base)
*   post period = event time  0..+win (same years as the event-study post periods)
*   post = 1 for treated observations with event time >= 0, 0 otherwise
*          (controls are always 0).
* The stacked windows themselves are built with the same win (neighbouring
* events bound the window, controls matched to the cohort's window years).
* Regression:  y = b * post + firm x cohort FE + year x cohort FE,
*              SE clustered by firm.
* Stars: * p < 0.05, ** p < 0.01, *** p < 0.001.
*
* Usage:  do stacked_prepost_did.do [win] [event_var] [ctrl]
*         (default win = 6, all six events, ctrl = never; see the event-study do file)
* Each regression is run with (item1_ctrl = 1) and without (0) the ln(Item 1 words) control.
* Output: output/event_study_item1_control/results/stacked_prepost_did[_win<win>][_<event>][_clean].csv

args win one_event ctrl
if "`win'" == "" local win 6
if "`ctrl'" == "" local ctrl never

local codes  "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes"
local outdir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/event_study_item1_control"
local outdir "`outdir'/results"
capture mkdir "`outdir'"
local outfile = cond(`win' == 6, "stacked_prepost_did", "stacked_prepost_did_win`win'")
if "`one_event'" != "" local outfile `outfile'_`one_event'
if "`ctrl'" == "clean" local outfile `outfile'_clean
local outfile `outfile'.csv

local events ceo_change_dummy ma_acquirer_dummy ma_acquirer_large_dummy divest_sale divest_sale_large shareholder_activism_dummy
if "`one_event'" != "" local events `one_event'
local yvars n_parent parent_enter parent_exit entry_share exit_share

tempname h
tempfile res
postfile `h' str48 event_var str12 yvar byte item1_ctrl double(b se t p) long(N n_firms n_events) ///
    double(pre_mean_treated r2_within) using "`res'"

foreach e of local events {
foreach y of local yvars {
    * Build the stacked sample (also runs the event-study regression, unused here).
    quietly do "`codes'/stacked_event_study_observed_event_year.do" `e' `y' `win' `ctrl'

    generate byte post = control == 0 & event_time >= 0
    label variable post "Treated x post (event time 0..+`win')"
    foreach ic in 1 0 {
    local cv = cond(`ic' == 1, "ln_item1_words", "")
    quietly reghdfe `y' post `cv', absorb(firm_id#event_year year#event_year) vce(cluster firm_id)

    local b  = _b[post]
    local se = _se[post]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    quietly count if e(sample) & control == 0 & event_time == 0
    local ne = r(N)
    quietly summarize `y' if e(sample) & control == 0 & event_time < 0
    local pm = r(mean)
    local r2w = e(r2_within)
    post `h' ("`e'") ("`y'") (`ic') (`b') (`se') (`t') (`p') (e(N)) (e(N_clust)) (`ne') (`pm') (`r2w')
    display as text "`e' ~ `y' [item1 ctrl `ic']: b = " %9.4f `b' "  se = " %9.4f `se' "  p = " %6.4f `p'
    }
}
}
postclose `h'

use "`res'", clear
generate int window = `win'
generate str3 stars = cond(p < 0.001, "***", cond(p < 0.01, "**", cond(p < 0.05, "*", "")))
generate double pct_of_pre_mean = 100 * b / pre_mean_treated
format b se pre_mean_treated %10.4f
format t pct_of_pre_mean %8.2f
format p %8.4f
order window event_var yvar item1_ctrl b se t p stars pct_of_pre_mean pre_mean_treated N n_firms n_events
list event_var yvar b se p stars pct_of_pre_mean N n_events, sepby(event_var) noobs abbreviate(16)
export delimited using "`outdir'/`outfile'", replace
