* Add strategy_news: 1 if the firm has >=1 RavenPack headline coded S/P/B by Gemini 3.8 Flash in that year, else 0.
* Source: firm_info/ravenpack_strategy_headlines/outputs/all/gemini38_firm_year.csv (via codes/strategy_news_firm_year.csv)
cd "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary"
import delimited using "codes/strategy_news_firm_year.csv", clear stringcols(1)
tempfile sn
save `sn'
use "panel/merged_parent_flow_panel.dta", clear
capture drop strategy_news
merge m:1 company_id year using `sn', keep(master match) gen(_m_sn)
gen byte strategy_news = (_m_sn == 3)
drop _m_sn
label variable strategy_news "RavenPack headline coded strategy shift/positioning change (S/P/B, Gemini 3.8) in year"
tab year strategy_news if year >= 2000
tab strategy_news
save "panel/merged_parent_flow_panel.dta", replace
