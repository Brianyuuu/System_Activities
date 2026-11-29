* Add strategy_news_v3 and strategy_news_main_v3 (Gemini 3.8 Flash, prompt v3; see firm_info/ravenpack_strategy_headlines/README.md).
* v3 = v1 labels re-judged twice with stricter prompts (subsidiary/unit/product renames, brand/product launches, marketing, restructuring, etc. -> N).
* _main_ = at least one qualifying headline from a mainstream source (relaxed tier). Older variables strategy_news / strategy_news_main are kept.
cd "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary"
tempfile a m
import delimited using "panel/strategy_news/strategy_news_v3_firm_year.csv", clear stringcols(1)
save `a'
import delimited using "panel/strategy_news/strategy_news_main_v3_firm_year.csv", clear stringcols(1)
save `m'
use "panel/merged_parent_flow_panel.dta", clear
capture drop strategy_news_v3
capture drop strategy_news_main_v3
merge m:1 company_id year using `a', keep(master match) gen(_ma)
gen byte strategy_news_v3 = (_ma == 3)
drop _ma
merge m:1 company_id year using `m', keep(master match) gen(_mm)
gen byte strategy_news_main_v3 = (_mm == 3)
drop _mm
label variable strategy_news_v3 "Strategy/positioning-change headline (S/P/B, Gemini 3.8, prompt v3) in year, all sources"
label variable strategy_news_main_v3 "strategy_news_v3 restricted to mainstream-source reports (relaxed tier)"
tab strategy_news_v3 strategy_news_main_v3
tab strategy_news strategy_news_v3
tab strategy_news_main strategy_news_main_v3
save "panel/merged_parent_flow_panel.dta", replace
