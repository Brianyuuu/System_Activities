* Add strategy_news_main: 1 if the firm-year has >=1 S/P/B headline (Gemini 3.8 Flash) reported by a mainstream source
* (relaxed tier: Bloomberg, WSJ/Dow Jones, NYT, FT, Reuters, AP, Barron's, WaPo, CNBC, Forbes, Fortune, MarketWatch, Fox Business, USA Today, etc.;
*  see firm_info/ravenpack_strategy_headlines/code/mainstream_check.py). Year = year of the first mainstream report of the headline.
cd "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary"
import delimited using "codes/strategy_news_main_firm_year.csv", clear stringcols(1)
tempfile sn
save `sn'
use "panel/merged_parent_flow_panel.dta", clear
capture drop strategy_news_main
merge m:1 company_id year using `sn', keep(master match) gen(_m_sn)
gen byte strategy_news_main = (_m_sn == 3)
drop _m_sn
label variable strategy_news_main "strategy_news restricted to mainstream-source reports (relaxed tier)"
tab strategy_news strategy_news_main
save "panel/merged_parent_flow_panel.dta", replace
