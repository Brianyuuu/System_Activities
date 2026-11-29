local c "/Users/brian/Dropbox/Wharton/SystemAct/full_run/analysis_primary/output/event_study_item1_control/codes"
foreach e in ma_acquirer_large_dummy divest_sale_large {
    do "`c'/stacked_prepost_did.do" 6 `e'
    do "`c'/plot_stacked_flow_event_studies.do" `e'
}
