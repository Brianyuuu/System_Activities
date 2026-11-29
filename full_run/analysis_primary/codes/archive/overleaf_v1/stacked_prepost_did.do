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
* Output: output/table/did/stacked_prepost_did[_win<win>][_<event>][_clean].csv;
*         ravenpack_* events go to output/ravenpack/did/, reprisk_* to output/reprisk/did/.

args win one_event ctrl
if "`win'" == "" local win 6
if "`ctrl'" == "" local ctrl never

local codes  "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes"
local outdir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output"
* Main events -> output/table/did; RavenPack / RepRisk events -> their own folders.
if substr("`one_event'", 1, 10) == "ravenpack_" {
    capture mkdir "`outdir'/ravenpack"
    local outdir "`outdir'/ravenpack/did"
}
else if substr("`one_event'", 1, 8) == "reprisk_" {
    capture mkdir "`outdir'/reprisk"
    local outdir "`outdir'/reprisk/did"
}
else local outdir "`outdir'/table/did"
capture mkdir "`outdir'"
local outfile = cond(`win' == 6, "stacked_prepost_did", "stacked_prepost_did_win`win'")
if "`one_event'" != "" local outfile `outfile'_`one_event'
if "`ctrl'" == "clean" local outfile `outfile'_clean
local outfile `outfile'.csv

local events ceo_change_dummy ma_acquirer_dummy ma_acquirer_large_dummy ///
    shareholder_activism_dummy divest_sale divest_sale_large
if "`one_event'" != "" local events `one_event'
local yvars n_parent parent_enter parent_exit entry_share exit_share

tempname h
tempfile res
postfile `h' str48 event_var str12 yvar double(b se t p) long(N n_firms n_events) ///
    double(pre_mean_treated r2_within) using "`res'"

foreach e of local events {
foreach y of local yvars {
    * Build the stacked sample (also runs the event-study regression, unused here).
    quietly do "`codes'/stacked_event_study_observed_event_year.do" `e' `y' `win' `ctrl'

    generate byte post = control == 0 & event_time >= 0
    label variable post "Treated x post (event time 0..+`win')"
    quietly reghdfe `y' post, absorb(firm_id#event_year year#event_year) vce(cluster firm_id)

    local b  = _b[post]
    local se = _se[post]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    quietly count if e(sample) & control == 0 & event_time == 0
    local ne = r(N)
    quietly summarize `y' if e(sample) & control == 0 & event_time < 0
    local pm = r(mean)
    local r2w = e(r2_within)
    post `h' ("`e'") ("`y'") (`b') (`se') (`t') (`p') (e(N)) (e(N_clust)) (`ne') (`pm') (`r2w')
    display as text "`e' ~ `y': b = " %9.4f `b' "  se = " %9.4f `se' "  p = " %6.4f `p'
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
order window event_var yvar b se t p stars pct_of_pre_mean pre_mean_treated N n_firms n_events
list event_var yvar b se p stars pct_of_pre_mean N n_events, sepby(event_var) noobs abbreviate(16)
export delimited using "`outdir'/`outfile'", replace
