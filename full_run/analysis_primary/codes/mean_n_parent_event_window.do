version 14.0
set more off

* Edit the default event variable or pass it as the first argument to do.
args event_var output_csv
if "`event_var'" == "" local event_var ma_acquirer_large_dummy
if `"`output_csv'"' == "" {
    local output_csv "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/descriptive/correct/mean_n_parent_`event_var'.csv"
}
local graph_dir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/descriptive/correct"
capture mkdir "`graph_dir'"

* Reuse the event windows and actual estimation sample from the reference model
* (raw means: no Item 1 control, so no Item 1 sample restriction).
global ES_ITEM1_CTRL 0
quietly do "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes/stacked_event_study_observed_event_year.do" `event_var'
keep if e(sample)
global ES_ITEM1_CTRL
generate byte relative_year = year - event_year
assert inrange(relative_year, -6, 6)

* Treated firms only (cohort windows around their own event years).
keep if control == 0

* Give each company one vote per relative year, even if it is in several cohorts.
collapse (mean) firm_n_parent=n_parent, by(firm_id relative_year)
collapse (mean) mean_n_parent=firm_n_parent (count) n_firms=firm_n_parent, by(relative_year)

* Include all thirteen periods, even when a cell has no firms.
tempfile summary
quietly save "`summary'"
clear
quietly set obs 13
generate byte relative_year = _n - 7
merge 1:1 relative_year using "`summary'", assert(master match) nogen
replace n_firms = 0 if missing(n_firms)

generate str32 event_variable = "`event_var'"
generate str7 group = "treated"
sort relative_year
order event_variable group relative_year mean_n_parent n_firms
label variable relative_year "Calendar year minus cohort event year"
label variable mean_n_parent "Average n_parent with equal weight per company"
label variable n_firms "Number of companies with observed n_parent"
format mean_n_parent %12.3f

export delimited using `"`output_csv'"', replace

twoway line mean_n_parent relative_year, sort cmissing(n) lcolor(navy) lwidth(medthick) ///
    title("Average n_parent, treated firms") subtitle("`event_var'", size(medsmall)) ///
    ytitle("n_parent") xtitle("Event time (years)") ///
    xlabel(-6(1)6, labsize(small)) ylabel(, angle(horizontal) labsize(small) format(%9.0g) grid glcolor(gs14)) ///
    xline(0, lcolor(gs10) lpattern(dash)) legend(off) ///
    scheme(s2color) graphregion(color(white)) plotregion(color(white)) ///
    name(n_parent_event_window, replace)
graph export "`graph_dir'/mean_n_parent_`event_var'_treated.png", ///
    name(n_parent_event_window) width(1600) replace
