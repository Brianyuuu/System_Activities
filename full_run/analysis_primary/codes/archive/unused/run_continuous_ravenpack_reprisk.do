version 14.0
set more off

* Runs stacked_event_study_continuous_event_year.do (firm + year FE panel
* regression of an outcome on one continuous variable) for each RavenPack /
* RepRisk variable and each outcome, and collects the coefficient on x.
* Outcomes: n_parent, f1_n_parent (t+1), entry_share, churn_share.
*
* Transform per variable: log = ln(1 + x) for skewed counts;
* std = standardized for means, shares, indices and day counts.
* Dropped as duplicates: ravenpack_css_count and ravenpack_nip_count
* (identical to ravenpack_news_count), ravenpack_ess_count (identical to
* ravenpack_event_count).

local codes "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes"
capture mkdir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/ravenpack"
local out   "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/ravenpack/continuous_ravenpack_reprisk.csv"

local specs ///
    ravenpack_news_count:log ravenpack_source_count:log ravenpack_news_days:std ///
    ravenpack_css_mean:std ravenpack_css_std:std ///
    ravenpack_positive_news_share:std ravenpack_negative_news_share:std ///
    ravenpack_nip_mean:std ravenpack_ess_mean:std ///
    ravenpack_event_count:log ravenpack_new_event_count:log ///
    ravenpack_ma_event_count:log ravenpack_legal_event_count:log ///
    ravenpack_labor_event_count:log ravenpack_env_event_count:log ///
    reprisk_rri_mean:std reprisk_rri_max:std reprisk_rri_year_end:std ///
    reprisk_peak_rri_year_end:std reprisk_country_sector_year_end:std ///
    reprisk_incident_count:log reprisk_e_count:log reprisk_s_count:log ///
    reprisk_g_count:log reprisk_high_severity_count:log ///
    reprisk_high_reach_count:log reprisk_novel_incident_count:log ///
    reprisk_unsharp_incident_count:log

tempname h
tempfile res
local yvars n_parent f1_n_parent entry_share churn_share

postfile `h' str12 yvar str40 variable str8 source str4 transform double(b se t p) ///
    long(N n_firms) double(r2_within) using "`res'"

foreach y of local yvars {
foreach s of local specs {
    gettoken v t : s, parse(":")
    local t = subinstr("`t'", ":", "", 1)
    local src = cond(substr("`v'", 1, 9) == "ravenpack", "RavenPack", "RepRisk")
    capture noisily quietly do "`codes'/stacked_event_study_continuous_event_year.do" `v' `t' `y'
    if _rc {
        display as error "`y' ~ `v' failed (rc = " _rc ")"
        post `h' ("`y'") ("`v'") ("`src'") ("`t'") (.) (.) (.) (.) (.) (.) (.)
        continue
    }
    local b  = _b[x]
    local se = _se[x]
    local tt = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`tt'))
    post `h' ("`y'") ("`v'") ("`src'") ("`t'") (`b') (`se') (`tt') (`p') ///
        (e(N)) (e(N_clust)) (e(r2_within))
}
}
postclose `h'

use "`res'", clear
generate str3 stars = cond(p < 0.01, "***", cond(p < 0.05, "**", cond(p < 0.1, "*", "")))
* Holm adjustment across variables, separately for each outcome.
generate byte ord = .
replace ord = 1 if yvar == "n_parent"
replace ord = 2 if yvar == "f1_n_parent"
replace ord = 3 if yvar == "entry_share"
replace ord = 4 if yvar == "churn_share"
sort ord p
by ord: egen int m = count(p)
by ord: generate double p_holm = min(1, (m - _n + 1) * p) if !missing(p)
by ord: replace p_holm = max(p_holm, p_holm[_n-1]) if _n > 1 & !missing(p_holm)
drop m
format b se t %9.3f
format p p_holm r2_within %9.4f
list yvar variable transform b se p p_holm stars N if p < 0.1, sepby(yvar) noobs abbreviate(30)
drop ord
export delimited using "`out'", replace
