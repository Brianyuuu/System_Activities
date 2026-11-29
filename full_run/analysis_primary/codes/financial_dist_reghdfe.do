version 14.0
set more off

* Financial performance vs. peer distance (Table 3 of overleaf_item1):
*   dist_top10      full sample        (uniq_dist/firm_year_distance_top10_embedding.dta)
*   dist_top10_np30 firms with n_parent > 30 in every year, peers recomputed (..._np30.csv)
* Plain panel reghdfe:
*   reghdfe y_h dist n_parent, absorb(company_id year) vce(cluster company_id)
* Control: n_parent (number of distinct parent activities in t).
* y winsorized 1/99 pooled; h = 0 (y in t), 1 (y in t+1), 2 (y in t+2), or 3 (y in t+3).
* Output: output/table/financial_dist/financial_dist_reghdfe.csv

local panel_file "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/panel/merged_parent_flow_panel.dta"
local dist_file  "/Users/brian/Dropbox/Wharton/SystemAct/full_run/uniq_dist/firm_year_distance_top10_embedding.dta"
* np30: top-10 distance recomputed among firms whose every firm-year has n_parent > 30 (uniq_dist/code/s4_top10_np30.py)
local np30_file "/Users/brian/Dropbox/Wharton/SystemAct/full_run/uniq_dist/firm_year_distance_top10_embedding_np30.csv"
local outdir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/table/financial_dist"
capture mkdir "`outdir'"

local yvars roa roic operating_margin net_margin sales_growth
local xvars dist_top10 dist_top10_np30

use "`panel_file'", clear
drop _merge
preserve
import delimited using "`np30_file'", clear varnames(1) case(preserve)
keep company_id year dist_top10_np30
tempfile np30
save `np30'
restore
merge 1:1 company_id year using "`dist_file'", keepusing(dist_top10)
drop _merge
merge 1:1 company_id year using `np30', keepusing(dist_top10_np30)
assert _merge != 2
keep if n_parent != .
isid company_id year, sort
foreach y of local yvars {
    quietly _pctile `y', p(1 99)
    quietly replace `y' = max(min(`y', r(r2)), r(r1)) if !missing(`y')
    forvalues k = 1/3 {
        generate double f`k'_`y' = .
        forvalues j = 1/`k' {
            by company_id: replace f`k'_`y' = `y'[_n+`j'] if year[_n+`j'] == year + `k'
        }
    }
}

tempname h
tempfile res
postfile `h' str16 yvar byte h str16 xvar double(b se p) str3 stars long(N n_firms) ///
    double(r2_within sd_x b_per_sd ymean) using "`res'"
foreach y of local yvars {
foreach hz in 0 1 2 3 {
foreach x of local xvars {
    local dep = cond(`hz' == 0, "`y'", "f`hz'_`y'")
    quietly reghdfe `dep' `x' n_parent, absorb(company_id year) vce(cluster company_id)
    local p = 2 * ttail(e(df_r), abs(_b[`x'] / _se[`x']))
    local st = cond(`p' < 0.001, "***", cond(`p' < 0.01, "**", cond(`p' < 0.05, "*", "")))
    quietly summarize `dep' if e(sample)
    local ym = r(mean)
    quietly summarize `x' if e(sample)
    local sdx = r(sd)
    post `h' ("`y'") (`hz') ("`x'") (_b[`x']) (_se[`x']) (`p') ("`st'") (e(N)) (e(N_clust)) ///
        (e(r2_within)) (`sdx') (_b[`x'] * `sdx') (`ym')
}
}
}
postclose `h'
use "`res'", clear
export delimited using "`outdir'/financial_dist_reghdfe.csv", replace
