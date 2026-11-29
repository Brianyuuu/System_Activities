version 14.0
set more off

* Runs stacked_event_study_observed_event_year.do for each event dummy and
* each outcome, and collects event-period coefficients plus joint tests:
*   pre:  event periods -6..-2 jointly = 0 (pre-trend check)
*   post: event periods 0..+6 jointly = 0
*   post_avg: average of the 0..+6 coefficients

local codes "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes"
local outdir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/table/es"
capture mkdir "`outdir'"

local events ceo_change_dummy ma_acquirer_dummy ma_acquirer_large_dummy ///
    shareholder_activism_dummy divest_sale divest_sale_large
local yvars n_parent f1_n_parent entry_share churn_share

tempname hc hs
tempfile coefs summ
postfile `hc' str32 event_var str12 yvar str4 period double(b se p) using "`coefs'"
postfile `hs' str32 event_var str12 yvar long(N n_firms n_events) ///
    double(p_pre p_post post_avg post_avg_se post_avg_p ymean) using "`summ'"

foreach e of local events {
foreach y of local yvars {
    capture noisily quietly do "`codes'/stacked_event_study_observed_event_year.do" `e' `y'
    if _rc {
        display as error "`e' ~ `y' failed (rc = " _rc ")"
        continue
    }
    local df = e(df_r)
    local N = e(N)
    local nf = e(N_clust)
    quietly count if e(sample) & control == 0 & event_time == 0
    local ne = r(N)
    quietly summarize `y' if e(sample)
    local ym = r(mean)

    local k 0
    foreach lab in -6 -5 -4 -3 -2 -1 0 +1 +2 +3 +4 +5 +6 {
        local ++k
        if `k' == 6 continue
        capture local b = _b[`k'.event_period]
        if _rc {
            post `hc' ("`e'") ("`y'") ("`lab'") (.) (.) (.)
            continue
        }
        local se = _se[`k'.event_period]
        local p = 2 * ttail(`df', abs(`b' / `se'))
        post `hc' ("`e'") ("`y'") ("`lab'") (`b') (`se') (`p')
    }
    quietly test 1.event_period 2.event_period 3.event_period 4.event_period 5.event_period
    local ppre = r(p)
    quietly test 7.event_period 8.event_period 9.event_period 10.event_period ///
        11.event_period 12.event_period 13.event_period
    local ppost = r(p)
    quietly lincom (7.event_period + 8.event_period + 9.event_period + 10.event_period ///
        + 11.event_period + 12.event_period + 13.event_period) / 7
    local pa = r(estimate)
    local pase = r(se)
    local pap = 2 * ttail(`df', abs(`pa' / `pase'))
    post `hs' ("`e'") ("`y'") (`N') (`nf') (`ne') (`ppre') (`ppost') ///
        (`pa') (`pase') (`pap') (`ym')
}
}
postclose `hc'
postclose `hs'

use "`summ'", clear
format p_pre p_post post_avg_p %9.4f
format post_avg post_avg_se ymean %10.4f
list, sepby(event_var) noobs abbreviate(12)
export delimited using "`outdir'/stacked_events_by_outcome_summary.csv", replace

use "`coefs'", clear
export delimited using "`outdir'/stacked_events_by_outcome_coefs.csv", replace
