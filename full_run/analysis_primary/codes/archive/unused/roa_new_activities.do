version 14.0
set more off

local panel_file "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/panel/merged_parent_flow_panel.dta"

use company_id year n_parent parent_enter total_assets_usd_mil roa using "`panel_file'", clear
keep if n_parent != .
isid company_id year, sort

* new activities: 首年及 t-1 未观测时设为缺失
by company_id: replace parent_enter = . if !(_n > 1 & year[_n-1] == year - 1)

* ln(总资产)
generate double ln_assets = ln(total_assets_usd_mil) if total_assets_usd_mil > 0

* roa 缩尾 1/99,再生成 t+1
quietly _pctile roa, p(1 99)
replace roa = max(min(roa, r(r2)), r(r1)) if !missing(roa)
by company_id: generate double f1_roa = roa[_n+1] if year[_n+1] == year + 1

* 回归
reghdfe roa    parent_enter,           absorb(company_id year) vce(cluster company_id)
reghdfe f1_roa parent_enter,           absorb(company_id year) vce(cluster company_id)
