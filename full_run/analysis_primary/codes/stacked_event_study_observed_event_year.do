version 14.0
set more off

* Edit the default event variable below or pass a variable name to do.
* Usage:  do stacked_event_study_observed_event_year.do [event_var] [yvar]
*
* yvar (outcome):
*   n_parent     (default)  n_parent in t
*   f1_n_parent             n_parent in t+1 (missing if t+1 not observed)
*   parent_enter            parents in t not in t-1
*   parent_exit             parents in t-1 not in t
*   entry_share             parent_enter / n_parent in t  (alias: enter_share)
*   exit_share              parent_exit / n_parent in t
*   churn_share             (parent_enter + parent_exit) / n_parent in t
*   All flow outcomes are missing in a firm's first observed year (the panel
*   counts every parent as an entry there) and when year t-1 is not observed
*   (gap in panel).
* Events and windows are always defined on years with observed n_parent;
* only observations with non-missing yvar enter the regression.
* Optional third argument win (default 6): window = event time -win..+win.
* Optional fourth argument ctrl (default never):
*   never  controls = firm-years with event_var == 0 from firms that never
*          have event_var == 1 in the outcome-observed panel.
*   clean  controls = firm-years with event_var == 0 from any firm that has no
*          event (in any panel year, outcome observed or not) within the
*          cohort's window [event_year - win, event_year + win].
*
* Constructed event variable (not stored in the panel):
*   ravenpack_scandal = 1 if ravenpack_css_mean is at or below the firm's own
*   10th percentile of ravenpack_css_mean (computed over all panel years with
*   css_mean), 0 otherwise; missing if css_mean is missing.
*   ravenpack_scandal<k> (e.g. ravenpack_scandal20) uses the firm's k-th percentile.
*   <var>_top<k> (e.g. reprisk_rri_max_top10) = 1 if <var> is at or above the
*   firm's own (100-k)th percentile of <var> AND <var> > 0, 0 otherwise;
*   missing if <var> is missing. The > 0 condition keeps zero-inflated counts
*   from flagging ordinary zero years. Stored internally as event_flag.
*   <var>_bottom<k> (e.g. ravenpack_css_mean_bottom10) = 1 if <var> is at or
*   below the firm's own k-th percentile (no sign condition); same as
*   ravenpack_scandal<k> for css_mean. Stored internally as event_flag.
args event_var yvar win ctrl
if "`event_var'" == "" local event_var ma_acquirer_large_dummy
if "`win'" == "" local win 6
if !inlist(`win', 1, 2, 3, 4, 5, 6) {
    display as error "win must be an integer from 1 to 6."
    exit 198
}
if "`ctrl'" == "" local ctrl never
if !inlist("`ctrl'", "never", "clean") {
    display as error "ctrl must be never or clean."
    exit 198
}
if "`yvar'" == "" local yvar n_parent
if "`yvar'" == "enter_share" local yvar entry_share
if !inlist("`yvar'", "n_parent", "f1_n_parent", "parent_enter", "parent_exit", ///
    "entry_share", "exit_share", "churn_share") {
    display as error "Unknown yvar `yvar'. Use n_parent, f1_n_parent, parent_enter, parent_exit, entry_share, exit_share or churn_share."
    exit 198
}

local panel_file "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/panel/merged_parent_flow_panel.dta"
if substr("`event_var'", 1, 17) == "ravenpack_scandal" {
    * ravenpack_scandal = firm's bottom 10%; ravenpack_scandal<k> = bottom k%.
    local scandal_pct = substr("`event_var'", 18, .)
    if "`scandal_pct'" == "" local scandal_pct 10
    confirm integer number `scandal_pct'
    use company_id ticker year n_parent parent_enter parent_exit ravenpack_css_mean using "`panel_file'", clear
    tempvar pk
    bysort company_id: egen double `pk' = pctile(ravenpack_css_mean), p(`scandal_pct')
    generate byte `event_var' = ravenpack_css_mean <= `pk' if !missing(ravenpack_css_mean)
    label variable `event_var' "css_mean at or below firm's own `scandal_pct'th percentile"
    drop ravenpack_css_mean `pk'
}
else if regexm("`event_var'", "^(.+)_top([0-9]+)$") {
    local top_base = regexs(1)
    local top_pct = regexs(2)
    if !inrange(`top_pct', 1, 99) {
        display as error "top percentage must be 1-99."
        exit 198
    }
    use company_id ticker year n_parent parent_enter parent_exit `top_base' using "`panel_file'", clear
    confirm numeric variable `top_base'
    tempvar pk
    bysort company_id: egen double `pk' = pctile(`top_base'), p(`=100 - `top_pct'')
    generate byte event_flag = `top_base' >= `pk' & `top_base' > 0 if !missing(`top_base')
    label variable event_flag "`top_base' in firm's own top `top_pct'% and > 0"
    drop `top_base' `pk'
    local event_var event_flag
}
else if regexm("`event_var'", "^(.+)_bottom([0-9]+)$") {
    local bot_base = regexs(1)
    local bot_pct = regexs(2)
    if !inrange(`bot_pct', 1, 99) {
        display as error "bottom percentage must be 1-99."
        exit 198
    }
    use company_id ticker year n_parent parent_enter parent_exit `bot_base' using "`panel_file'", clear
    confirm numeric variable `bot_base'
    tempvar pk
    bysort company_id: egen double `pk' = pctile(`bot_base'), p(`bot_pct')
    generate byte event_flag = `bot_base' <= `pk' if !missing(`bot_base')
    label variable event_flag "`bot_base' in firm's own bottom `bot_pct'%"
    drop `bot_base' `pk'
    local event_var event_flag
}
else {
    use company_id ticker year n_parent parent_enter parent_exit ravenpack_news_count item1_words `event_var' using "`panel_file'", clear
}
isid company_id year, sort
* strategy_news* are defined only where RavenPack covers the firm-year.
if substr("`event_var'", 1, 13) == "strategy_news" keep if n_parent != . & ravenpack_news_count != .
drop ravenpack_news_count
* Control: log Item 1 words (missing -> obs dropped by reghdfe).
generate double ln_item1_words = ln(item1_words) if item1_words > 0 & !missing(item1_words)
drop item1_words

* All event years, including years without an observed outcome (used by ctrl = clean).
tempfile all_events
preserve
quietly keep if `event_var' == 1
keep company_id year
rename year any_event_year
quietly save "`all_events'"
restore

keep if n_parent != .

* Outcomes (n_parent is observed in every remaining row).
by company_id: generate byte prev_obs = _n > 1 & year[_n-1] == year - 1
by company_id: generate double f1_n_parent = n_parent[_n+1] if year[_n+1] == year + 1
replace parent_enter = . if !prev_obs
replace parent_exit = . if !prev_obs
generate double entry_share = parent_enter / n_parent
generate double exit_share = parent_exit / n_parent
generate double churn_share = (parent_enter + parent_exit) / n_parent
drop prev_obs
confirm numeric variable `event_var'
assert inlist(`event_var', 0, 1) | missing(`event_var')
quietly count if `event_var' == 1
if r(N) == 0 {
    display as error "`event_var' has no observations marked as events (1)."
    exit 2000
}
egen long firm_id = group(company_id)

* Classify firms and identify events in the outcome-observed panel.
bysort firm_id: egen byte ever_event = max(`event_var' == 1)
generate byte usable = !missing(`yvar', `event_var')
tempfile panel treated cohort_years
quietly save "`panel'"

* Build one window per flagged company-year. Other event years bound the window.
keep if `event_var' == 1
keep firm_id year
rename year event_year
bysort firm_id (event_year): generate int first_year = event_year - `win'
by firm_id: replace first_year = max(first_year, event_year[_n-1] + 1) if _n > 1
by firm_id: generate int last_year = event_year + `win'
by firm_id: replace last_year = min(last_year, event_year[_n+1] - 1) if _n < _N
generate byte window_size = last_year - first_year + 1
expand window_size
bysort firm_id event_year: generate int year = first_year + _n - 1
generate byte event_time = year - event_year
keep firm_id year event_year event_time

merge m:1 firm_id year using "`panel'", keep(match) nogen
keep if usable
if _N == 0 {
    display as error "No usable treated observations for `event_var'."
    exit 2000
}
assert (`event_var' == 1) == (event_time == 0)
generate byte control = 0
quietly save "`treated'"

* Match observed zero years from control firms by calendar year and cohort.
keep year event_year
quietly duplicates drop
quietly save "`cohort_years'"

use "`panel'", clear
if "`ctrl'" == "never" {
    keep if ever_event == 0 & `event_var' == 0 & usable
    joinby year using "`cohort_years'"
}
else {
    keep if `event_var' == 0 & usable
    joinby year using "`cohort_years'"
    * Drop firm x cohort pairs where the firm has any event inside the cohort window.
    tempfile cand
    quietly save "`cand'"
    keep company_id event_year
    quietly duplicates drop
    joinby company_id using "`all_events'", unmatched(master)
    generate byte dirty = _merge == 3 & inrange(any_event_year, event_year - `win', event_year + `win')
    collapse (max) dirty, by(company_id event_year)
    merge 1:m company_id event_year using "`cand'", assert(match) nogen
    keep if dirty == 0
    drop dirty
}
if _N == 0 {
    display as error "No matched control observations for `event_var'. Check coverage of confirmed zeros."
    exit 2000
}
generate byte control = 1
append using "`treated'"
drop ever_event usable
isid firm_id event_year year, sort

generate byte event_period = event_time + 7 if control == 0
replace event_period = 6 if control == 1
label define event_period_label 1 "-6" 2 "-5" 3 "-4" 4 "-3" 5 "-2" 6 "-1 (base)" ///
    7 "0" 8 "+1" 9 "+2" 10 "+3" 11 "+4" 12 "+5" 13 "+6", replace
label values event_period event_period_label
label variable event_period "Event period for `event_var'"
label variable event_year "Cohort year"
label variable control "1 = control for this cohort"

display as text "Event variable = `event_var'"
display as text "Outcome        = `yvar'"
display as text "Window / ctrl  = +-`win' / `ctrl'"
* ln(Item 1 words) control on by default; set global ES_ITEM1_CTRL 0 to drop it
* (mean_n_parent_event_window.do does, so its e(sample) has no Item 1 restriction).
local es_ctrl = cond("$ES_ITEM1_CTRL" == "0", "", "ln_item1_words")
reghdfe `yvar' ib6.event_period `es_ctrl', ///
    absorb(firm_id#event_year year#event_year) vce(cluster firm_id)
