version 14.0
set more off

* Financial performance vs. business positioning (plain panel reghdfe, no
* stacking, no event study).
*
*   y (financial, winsorized 1/99 pooled):
*       roa, roic, operating_margin, net_margin, sales_growth
*   x (positioning):
*       n_parent     total parent activities in t
*       parent_enter new parent activities in t (not in t-1)
*       churn_share  (parent_enter + parent_exit) / n_parent in t
*     Flows are missing in a firm's first year and when t-1 is not observed.
*   timing h: 0 = y in t (contemporaneous), 1 = y in t+1 (missing if t+1 not observed)
*   spec:  base = x only
*          ctrl = x + ln(total assets in t)
*          joint = n_parent + parent_enter + churn_share together (+ ln assets)
*
*   reghdfe y_h x [ln_assets], absorb(company_id year) vce(cluster company_id)
*
* Output: output/table/financial/financial_positioning_reghdfe.csv
*   b, se, p, stars (* .05, ** .01, *** .001), N, firms, within R2,
*   sd_x, b_per_sd (= b * sd of x in the estimation sample),
*   pct_of_ymean (b_per_sd / mean of y, in %).
*
* Run: do financial_positioning_reghdfe.do

local panel_file "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/panel/merged_parent_flow_panel.dta"
local outdir "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/table/financial"
capture mkdir "`outdir'"

local yvars roa roic operating_margin net_margin sales_growth
local xvars n_parent parent_enter churn_share

use company_id year n_parent parent_enter parent_exit total_assets_usd_mil `yvars' ///
    using "`panel_file'", clear
keep if n_parent != .
isid company_id year, sort

* Positioning variables (same construction as the stacked event study).
by company_id: generate byte prev_obs = _n > 1 & year[_n-1] == year - 1
replace parent_enter = . if !prev_obs
replace parent_exit = . if !prev_obs
generate double churn_share = (parent_enter + parent_exit) / n_parent
generate double ln_assets = ln(total_assets_usd_mil) if total_assets_usd_mil > 0

* Winsorize financial ratios at the pooled 1st / 99th percentiles, then leads.
foreach y of local yvars {
    quietly _pctile `y', p(1 99)
    quietly replace `y' = max(min(`y', r(r2)), r(r1)) if !missing(`y')
    by company_id: generate double f1_`y' = `y'[_n+1] if year[_n+1] == year + 1
}
summarize `yvars' `xvars' ln_assets

tempname h
tempfile res
postfile `h' str16 yvar byte h str8 spec str14 xvar double(b se p) str3 stars ///
    long(N n_firms) double(r2_within sd_x b_per_sd ymean pct_of_ymean) using "`res'"

foreach y of local yvars {
foreach hz in 0 1 {
    local dep = cond(`hz' == 0, "`y'", "f1_`y'")
    foreach spec in base ctrl joint {
        local models `xvars'
        if "`spec'" == "joint" local models joint
        foreach m of local models {
            local rhs `m'
            if "`spec'" == "joint" local rhs `xvars'
            if "`spec'" != "base" local rhs `rhs' ln_assets
            quietly reghdfe `dep' `rhs', absorb(company_id year) vce(cluster company_id)
            local df = e(df_r)
            local N = e(N)
            local nf = e(N_clust)
            local r2 = e(r2_within)
            quietly summarize `dep' if e(sample)
            local ym = r(mean)
            local xlist = cond("`spec'" == "joint", "`xvars'", "`m'")
            foreach x of local xlist {
                quietly summarize `x' if e(sample)
                local sdx = r(sd)
                local b = _b[`x']
                local se = _se[`x']
                local p = 2 * ttail(`df', abs(`b' / `se'))
                local st = cond(`p' < 0.001, "***", cond(`p' < 0.01, "**", cond(`p' < 0.05, "*", "")))
                post `h' ("`y'") (`hz') ("`spec'") ("`x'") (`b') (`se') (`p') ("`st'") ///
                    (`N') (`nf') (`r2') (`sdx') (`b' * `sdx') (`ym') (100 * `b' * `sdx' / `ym')
            }
        }
    }
}
}
postclose `h'

use "`res'", clear
format b se b_per_sd ymean %10.5f
format p r2_within %6.4f
format pct_of_ymean %7.2f
list yvar h spec xvar b se stars N b_per_sd pct_of_ymean, sepby(yvar h spec) noobs abbreviate(12)
export delimited using "`outdir'/financial_positioning_reghdfe.csv", replace
