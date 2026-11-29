version 14.0
set more off

* Stacked event-study plots (stacked_event_study_observed_event_year.do) for
* n_parent (level) and parent flows: parent_enter, parent_exit, entry_share,
* exit_share. CIs drawn as capped line segments.
* One combined PNG per event (5 panels; no separate per-outcome PNGs), and a CSV of
* all event-period coefficients (base period -1 = 0).
*
* Usage:  do plot_stacked_flow_event_studies.do [event_var] [ctrl] [win]
*   no event_var (or "."): the six default events; ctrl never (default) or clean;
*   win = event window -win..+win (default 6).
*   Files get a "_win<win>" suffix when win != 6 and a "_clean" suffix when
*   ctrl = clean; a single-event run writes its own coefficient CSV
*   (event_study_flows_coefs_<event>[_win<win>][_clean].csv).

args one_event ctrl win
if "`one_event'" == "." local one_event
if "`ctrl'" == "" local ctrl never
if "`win'" == "" local win 6
local sfx = cond(`win' == 6, "", "_win`win'") + cond("`ctrl'" == "clean", "_clean", "")
local nper = 2 * `win' + 1
local kfirst = 7 - `win'
local klast = 7 + `win'

local codes  "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/codes"
local outroot "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output"
* Main events: plots -> event_study_flows/plots, CSV -> event_study_flows/results.
* RavenPack / RepRisk events: everything -> <source>/event_study.
local outdir "`outroot'/event_study_flows/plots"
local csvdir "`outroot'/event_study_flows/results"
if substr("`one_event'", 1, 10) == "ravenpack_" {
    capture mkdir "`outroot'/ravenpack"
    local outdir "`outroot'/ravenpack/event_study"
    local csvdir "`outdir'"
}
if substr("`one_event'", 1, 8) == "reprisk_" {
    capture mkdir "`outroot'/reprisk"
    local outdir "`outroot'/reprisk/event_study"
    local csvdir "`outdir'"
}
capture mkdir "`outroot'/event_study_flows"
capture mkdir "`outdir'"
capture mkdir "`csvdir'"

local events ceo_change_dummy ma_acquirer_dummy ma_acquirer_large_dummy ///
    shareholder_activism_dummy divest_sale divest_sale_large
if "`one_event'" != "" local events `one_event'
local yvars n_parent parent_enter parent_exit entry_share exit_share

local lab_n_parent     "Number of parents (level)"
local lab_parent_enter "Parents entering (count)"
local lab_parent_exit  "Parents exiting (count)"
local lab_entry_share  "Enter share (enter / n_parent)"
local lab_exit_share   "Exit share (exit / n_parent)"

tempname h
tempfile coefs
postfile `h' str48 event_var str12 yvar int event_time double(b se lo hi p) ///
    long(N n_events) double(p_pre p_post) using "`coefs'"

local ctitle = cond("`ctrl'" == "clean", " (clean controls)", "") + cond(`win' == 6, "", ", window +-`win'")
foreach e of local events {
    local panels
    foreach y of local yvars {
        quietly do "`codes'/stacked_event_study_observed_event_year.do" `e' `y' `win' `ctrl'
        local df = e(df_r)
        local N = e(N)
        quietly count if e(sample) & control == 0 & event_time == 0
        local ne = r(N)
        * Pre test: event times -win..-2; post test: 0..+win.
        local ppre = .
        if `win' >= 2 {
            local pre_terms
            forvalues k = `kfirst'/5 {
                local pre_terms `pre_terms' `k'.event_period
            }
            quietly test `pre_terms'
            local ppre = r(p)
        }
        local post_terms
        forvalues k = 7/`klast' {
            local post_terms `post_terms' `k'.event_period
        }
        quietly test `post_terms'
        local ppost = r(p)
        local tc = invttail(`df', 0.025)

        forvalues k = `kfirst'/`klast' {
            local et = `k' - 7
            if `k' == 6 {
                post `h' ("`e'") ("`y'") (`et') (0) (0) (0) (0) (.) (`N') (`ne') (`ppre') (`ppost')
                continue
            }
            local b = _b[`k'.event_period]
            local se = _se[`k'.event_period]
            local p = 2 * ttail(`df', abs(`b' / `se'))
            post `h' ("`e'") ("`y'") (`et') (`b') (`se') (`b' - `tc' * `se') ///
                (`b' + `tc' * `se') (`p') (`N') (`ne') (`ppre') (`ppost')
        }

        * Plot from e(b) / e(V) of the regression just run.
        preserve
        matrix B = e(b)
        matrix V = e(V)
        clear
        quietly set obs `nper'
        generate int event_time = _n - `win' - 1
        generate double b = .
        generate double se = .
        forvalues k = `kfirst'/`klast' {
            local row = `k' - `kfirst' + 1
            local c = colnumb(B, "`k'.event_period")
            if `k' == 6 | missing(`c') {
                quietly replace b = 0 in `row'
                quietly replace se = 0 in `row'
                continue
            }
            quietly replace b = B[1, `c'] in `row'
            quietly replace se = sqrt(V[`c', `c']) in `row'
        }
        generate double lo = b - `tc' * se
        generate double hi = b + `tc' * se

        local ppre_s : display %5.3f `ppre'
        local ppost_s : display %5.3f `ppost'
        local yfmt = cond(strpos("`y'", "share"), "%5.2f", "%5.0f")
        twoway ///
            (rcap lo hi event_time, lcolor(navy) lwidth(medthin) msize(small)) ///
            (connected b event_time, lcolor(navy) mcolor(navy) msymbol(circle) msize(small)), ///
            title("`lab_`y''", size(medium)) ///
            subtitle("events = `ne'; pre p = `ppre_s'; post p = `ppost_s'", size(small)) ///
            note("Event: `e'. 95% CI, SE clustered by firm.", size(vsmall)) ///
            ytitle("Coef. (base = -1)", size(small)) xtitle("Event time (years)", size(small)) ///
            xlabel(-`win'(1)`win', labsize(small)) ylabel(#5, angle(horizontal) labsize(small) format(`yfmt') grid glcolor(gs14)) ///
            yline(0, lcolor(gs8)) xline(-0.5, lcolor(gs10) lpattern(dash)) legend(off) ///
            scheme(s2color) graphregion(color(white)) plotregion(color(white)) ///
            name(g_`y', replace)
        local panels `panels' g_`y'
        restore
    }
    * Row 1: n_parent, parent_enter, parent_exit; row 2: (blank), entry_share, exit_share.
    graph combine `panels', cols(3) holes(4) title("`e'`ctitle'", size(medium)) imargin(small) ///
        graphregion(color(white)) name(g_comb, replace) xsize(15) ysize(8)
    quietly graph export "`outdir'/es_`e'_flows_combined`sfx'.png", name(g_comb) width(2400) replace
    graph drop _all
}
postclose `h'

use "`coefs'", clear
local cname = cond("`one_event'" == "", "event_study_flows_coefs`sfx'.csv", "event_study_flows_coefs_`one_event'`sfx'.csv")
export delimited using "`csvdir'/`cname'", replace
