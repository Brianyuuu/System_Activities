# Full Pipeline: Item 1 Text, Phrase Extraction, Taxonomy Discovery and Phrase Assignment

Last updated: 2026-11-30. This document covers only the steps that produced the current results: the Item 1 text store and the phrases extracted from it, the v1 catalog (21,713 parents), the phrase–parent assignments made on it, and the v4 catalog (19,414 parents) derived from v1 by merging. Abandoned attempts and side branches are left out. These include the 19,587-parent label-only merge (except where its pairs were reused for v4), the 20,334 → 8,986/9,257 aggressive merge branch, the sequence of verifier prompt experiments, the GPT-OSS-20B full-catalog assignment experiment, the older 128-phrase screening flow, and the earlier GLM screening runs. Unless stated otherwise, paths are relative to `/Users/brian/Dropbox/Wharton/SystemAct/across_industry/`.

# Part I. Item 1 Text and Phrase Extraction

This part describes how the phrases used in the final assignment (Part III) were produced. The phrases used earlier to build the taxonomy (Part II) came from earlier extraction versions, noted where they are used.

## 1. One 10-K per firm-year

10-K filings are downloaded from WRDS (code `parcc_phrase/10k/main.py`, stages plan → download → process → phrase). For each firm-year, the filer's CIK at that time is recovered from the CIK identity bridge and the WRDS CUSIP/GVKEY link history. One original (non-amended) annual report is then chosen by a fixed ordering on link dates, filing and report dates, form type, file size and accession, and the choice is recorded in `filing_plan.csv`. The firm-year registry (`firm_year_registry_20261029_v1`) covers 160 industries and 97,596 panel firm-years; 41,116 of them have a selected, hash-verified filing. Each 10-K may be used for at most one firm-year.

## 2. Locating Item 1

An Item 1 boundary runs from a credible "Item 1. Business" heading to the first credible Item 1A or Item 2 heading that follows it. Table-of-contents entries and in-text citations such as `under "Item 1. Business"` are not headings, and Item 1A/1B/1C are not mistaken for Item 1 (`item1_boundary_v5_5.py`).

Two independent methods were run on every filing in the registry (PARCC work directory `phrase_fleet_20261027/provenance/item1_full_20261030/`):
- for HTML filings, a DOM extractor (lxml, version dom_v8) compared with a locator on the rendered plain text;
- for plain-text filings, the plain-text locator compared with the original regex extractor (`phrase_glm_20260928/10k/src/clean_data.py`, 28 September version).

When the two methods agreed in both directions on at least 97% of the text, the Item 1 was accepted automatically; this covered 38,163 filings. The remaining filings were resolved by choosing the most plausible of up to three versions: method A, method B, and the Item 1 previously used for phrase extraction. Versions whose word counts differ by 10% or less count as the same. 82 filings in the 9 industries whose phrases were already finished were checked by hand. For the rest, versions that agreed were accepted automatically, and the others were judged by 32 Haiku subagents, with spot checks only. Where no version was usable, Haiku subagents located the headings from a map of heading positions and a script cut the text deterministically, subject to a boundary check.

## 3. External references and cross-references

Only contiguous Item 1 body text is used. Text in other parts of the filing is never stitched in. Concretely:
- If Item 1 is incorporated by reference from another document, such as the annual report to shareholders filed as an exhibit, the firm-year gets no Item 1.
- If the 10-K is in cross-reference index form, where Item 1 is only a list of page references to sections scattered across the annual report, the firm-year also gets no Item 1. The text is not reconstructed.
- Pointers inside Item 1 to other items ("see Item 1A", "see Item 7") are not followed; the Item 1 boundary stops at the next item heading.

The one exception is a separate supplement for firms whose Item 1 explicitly sends the reader to the MD&A (Item 7) for the business description. Haiku classified every sentence in Item 1 that points to Item 7, together with its context, and borderline cases were reviewed. This identified 359 10-Ks from 32 companies (`manual_item7_overview_strategy_20261102/v2_reliable_20261102/`). From those, only MD&A passages that are genuine business content, are not already in Item 1, and are copied verbatim, checked mechanically, were kept. The formal supplement layer covers 51 10-Ks from four firms with a thin Item 1: Foot Locker 2010–18, Occidental 2002–25, Wiley 2005–17 and AGL 2003–12. Their passages were run through the full DeepSeek phrase pipeline (section 4), which gave 2,975 phrases, and the two batches were registered in the phrase library as extra batches (PARCC `phrase_glm_20260928/10k/phrase_library_item7_supplement_20261103/`). The publication manifest that feeds the final assignment (`phrase_mix_final/_meta/latest/manifest.jsonl`, 33,279 entries) contains no Item 7 entries, so this supplement does not appear to be part of the current matrices.

The final Item 1 store is `/vast/projects/mtranc/wharton/phrase_glm_20260928/10k/item1_final_20261031/<industry>/<firm>__<company_id>/<year>_<accession>.txt`, with `manifest.csv`, `firm_year_coverage.csv` and `firm_years_without_item1.csv`. It holds 40,916 reports. 228 firm-years have no Item 1: 226 are excluded by the rules above, and two (PetSmart FY2014 and Dial FY1995) have no usable source.

## 4. Phrase extraction

The current extraction pipeline is `pipeline9-native-compact-v2-20261102` (build `native-clean-v2-r4`). Code, prompts and the file hash manifest are frozen in PARCC `phrase_fleet_20261027/provenance/native_clean_rollout_20261102/release/`, and the orchestration is `runtime/lib/latest_phrase_pipeline.py`. Each report's input is its Item 1 from the final store, checked against the SHA-256 in the manifest before any call is made. Every LLM step uses DeepSeek v4 Flash with low thinking, sent through five DeepSeek API keys. Requests that return invalid JSON are split and retried. The nine steps are:

1. Actor and activity extraction (LLM; prompt `01_actor_context_clausal_v5_3.txt`). Item 1 is cut into chunks of about 3,000 characters and then into target clauses (clause threshold 350 characters). Each record holds one target clause plus the preceding context; the context is used only to resolve pronouns and short names, not as evidence. The model must evaluate every clause and output each explicit actor–activity pair, with the actor's class and relation to the focal firm. Three rules govern the actor:
   - An asset owned by the focal firm (such as "our distribution center") is resolved to the focal firm, not treated as a separate actor.
   - Activities of subsidiaries, controlled companies, joint ventures, affiliates, divisions and owned brands count as the focal firm's.
   - An action by a customer or member is turned into the firm's counterpart activity only when the object is the firm's own named offering in the same clause, for example "customers redeem points in our Rewards program".

   Invalid output is retried with a repair prompt.
2. Focal-actor filter (deterministic; `02_filter_cross_industry_focal.py`). A pair is kept only if its actor is the firm itself ("we", "our", "the company", the company name or the ticker) or is classed as focal firm, controlled subsidiary, or joint venture or affiliate. A report with no kept pair finishes with zero phrases.
3. Mechanism-type audit (LLM, 8 candidates per request; prompt `03_2_candidate_mechanism_type_v5_3.txt`). For each candidate the model first picks one category internally: operating model, service configuration, procurement or supply contract, partnership or capacity arrangement, asset operation, program rule or administration, ownership or outsourcing choice, transaction, or non-mechanism. Using that category, it returns five yes/no judgments. A candidate is rejected only when it is a financial fact, a count or scale result, an action by an external actor, a one-off event that leaves no enduring arrangement, or routine administration. A transaction passes only if it sets up an enduring arrangement.
4. Input preparation (deterministic). The kept activity phrases are passed on unchanged.
5. Core mechanism phrase (LLM, 4 records per request; prompt `05_decompose_mechanism_phrases_generic.txt`). Each activity phrase is rewritten as a short verb phrase, without a subject, stating what the firm actually does or provides, in 3–25 words. Framing, intent, benefits and marketing language are removed. No company, brand, place, number or other entity that is absent from the phrase may be added. Genuinely independent action families are separated by semicolons.
6. Atomization (LLM, 4 records per request; prompt `06_atomize_core_mechanism_phrase_v5_7.txt`). Core phrases are split into complete atomic phrases wherever coordinated actions, objects, channels, sources, markets, contract modes or delivery methods would otherwise hide distinct ways of doing the activity. A shared verb or object is copied into every atom, so no atom is a fragment; distinguishing qualifiers are kept. For example, "purchase critical inputs on the spot market, from qualified suppliers, and under contracts" becomes three atoms.
7. Atomic contextual audit (LLM, 8 atoms per request; prompt `07_atomic_contextual_audit_v5_2.txt`). Each atom is checked against its source sentence, with the pre-split phrase used only to resolve the actor. The model returns nine yes/no flags. An atom is kept only if all of the following hold:
   - the source supports it;
   - the focal firm (or a retained subsidiary or unit) performs it;
   - it is an actual action;
   - it is continuing or an enduring arrangement;
   - it is not mainly a one-off or dated event, a status, count or feature statement, an action by an external actor, routine HR, compliance or administration, or a bare scale or status detail.

   A launch that sets up a named recurring service counts as enduring; forward-looking plans do not count.
8. Specificity audit (deterministic; `13_audit_phrase_specificity.py`). An atom is rejected if it is a generic verb (provide, offer, sell, market, manufacture, produce, distribute, develop, create, launch, introduce, commercialize) followed only by a generic object (products, services, solutions, goods, operations, business, offerings) or only by the focal-firm placeholder.
9. Export (`14_export_atom_phrases_slim.py`) to `final/atom_mechanism_phrases_03_2.csv`, plus `latest_pipeline_summary.json` with the row count after each step.

Entity-name replacement and exact and semantic deduplication are switched off in this version: every source-grounded atom is kept, including repetitions. All years of a firm use the same extraction model. The published phrase files are in PARCC `phrase_mix_final/ds/<industry>/<company>/<year>_<accession>_ds.csv`. Each row carries `atom_mechanism_phrase`, `activity_phrase`, `original_sentence`, `prior_context`, the company, year and accession identifiers, `source_sha256`, and the semantic review fields `semantic_review_flags` and `semantic_release_status`. `phrase_mix_final/glm/` is an archive of GLM-extracted files and is not used. These DeepSeek phrases are the input to Part III.

# Part II. Taxonomy Discovery

The taxonomy was built as one chain. Each step starts from the output of the step before it:

riginal_40 (7,998) → merge of the 10-firm new parents, then append_10 (9,389) → Rounds 1–4 (11,423) → Rounds 5–45 (27,097) → merge and label rewrite (20,334) → industry-coverage enrichment and merging (21,713, v1) → co-occurrence merging (v4, 19,414).

## 0. Rules that apply throughout

The action recall group is a hard boundary. The manually curated action grouping table, `raise_from_c/untitled folder/llm_action_recall_groups_curated.csv` (530 groups), defines it. Parents may not cross action groups during parent generation, existing-parent matching, or merging. The boundary was dropped only in the embedding + Gemini merging of the enrichment stage.

The phrase is the classification unit. Each phrase carries a `phrase_id`, the full phrase text, a `primary_action` and a `primary_object`. The action and object are taken deterministically from the first entries of the `actions` and `objects` lists in the extraction output, and `action_group_name` is mapped from the table above. Singleton parents are allowed. Labels with no testable boundary, such as "provide products", "perform services" or "produce content", are not allowed as a way to reduce the parent count.

## 1. Initial taxonomy: original_40 (7,998 parents)

Sample: Item 1 text for 40 firms × 7 years, 22,298 phrases extracted with GPT-OSS-20B. Code: `raise_from_phrase/work_codes/`, entry point `src/run_phrase_taxonomy.py`. The six steps are:

1. Prepare the input and map each action to its action group.
2. For action groups with more than 100 phrases, PARCC GPT-OSS-120B generates object recall groups, followed by two rounds of cross-batch consolidation. Object groups are used only for recall and to decide which phrases share a chunk; they are not final parents.
3. DeepSeek v4 Flash generates parents directly from the full phrases (low reasoning, about 40 phrases per chunk).
4. All parents produced for one action group, across all chunks, are sent in a single DeepSeek call for a cross-chunk audit. Each parent is shown only with its label and one representative phrase. The audit returns merge, split and relabel suggestions, which are used only as review leads.
5. Within each action group, parents whose labels are identical after normalization form a family. Using the full phrase evidence, the model keeps the family, merges it, or moves individual phrases to another parent.
6. Export.

This step produced 10,206 parents (`raise_from_phrase/runs/forty_firms_selected7_gpt_oss_20b_medium_v15_phrase_taxonomy_v2_action_members/workflow/06_final/`). Each action group was then regenerated with the "coherent category" prompt and semantically audited, which gave the 7,998-parent original_40 baseline (`raise_from_phrase/run/run2/parents_mergd_tax.csv`). No step-by-step record of the reduction from 10,206 to 7,998 was found.

## 2. Merging the 10-firm new parents, then append_10 (9,389 parents)

A further 4,514 phrases from 10 other firms were compared pair by pair with the 7,998 parents: GPT-OSS-120B recalled candidates and the V9 verifier reviewed each pair. The 3,511 phrases without a direct match were passed to DeepSeek, which generated 1,641 new parents. Combined with the existing parents this gave 9,639. After normalized-label deduplication and a DeepSeek-flash full-phrase review of 1,499 same-label families, the result was 9,293 parents and 25,809 phrases (`extension_full/output/combined_original_plus_new_taxonomy/`).

Next, 10 firm-years (591 phrases) were drawn at random from the 500-filing PARCC pool. 49 phrases matched existing parents directly, and the rest generated 314 new parents. After global deduplication the catalog had 9,389 parents (`extension_full/output/parcc_random10_taxonomy_extension/`). This was the starting taxonomy for Round 1.

## 3. Rounds 1–4 (11,423 parents)

Code package: `extension_full/`, entry point `codes/pipeline/run_ten_rounds.py`. The sampling ledger is frozen in `state/parcc_1000x10/`: each round draws 1,000 phrases with no overlap across rounds. Round N must use the `final_taxonomy/csv/parents.csv` and assignments of round N−1 as its baseline. The code checks that no phrase assigned in the previous round has been dropped. Each round runs these steps:

1. Placeholder gate. A phrase is excluded if its action is launch, produce, provide or create and its object reduces to the focal firm or a controlled business.
2. GPT-OSS-120B matches each phrase against existing parents in the same action group. This step is tuned for recall.
3. GPT-OSS-120B checks every candidate pair with the V9.3 verifier, which labels each pair direct, broader or omit. Under V9.3, a missing mechanism may not be filled in from partial evidence. "Broader" only means the parent carries less information than the phrase; it may not add a proposition the phrase does not contain. Only direct pairs are assigned to existing parents. If a phrase has several direct matches, GPT-OSS chooses among them.
4. Phrases judged broader or omit, and phrases with no candidates, go to DeepSeek-flash, which generates new parents. These are appended to the current taxonomy and tagged with the round's `parent_source` (1000_N).
5. New parents are matched against existing parents in the same action using OpenAI text-embedding-3-small, on both the label view and the label+scope view. Candidate pairs with cosine ≥ 0.65 go to DeepSeek V2.1, which audits them phrase by phrase. Its test is close containment, with a guard against unrelated elements. Phrases that fit are moved into the existing parent. The rest stay in the new parent, or the new parent is rewritten so its boundary fits them.
6. Validation: phrase IDs are unique, no parent crosses an action boundary, and no two parents in the same action share a normalized label. The result becomes the next round's baseline.

Parent counts at the end of each round were 9,998, 10,495, 10,971 and 11,423. Round 4 has 30,397 phrase assignments. By source, its parents are 9,039 from original_40, 350 from append_10, and 609, 497, 476 and 452 from 1000_1 through 1000_4. The share of phrases hitting an existing parent rose from 11.8% to 46.6% (per-round record in `extension_full/ASSIGNMENT.md`).

## 4. Rounds 5–45: completing the 500-filing pool (27,097 parents)

The workflow was the same as in Rounds 1–4. It ran on PARCC Slurm, one round at a time, each round starting only after the previous one finished successfully (`afterok`). The PARCC project directory is `/vast/projects/mtranc/wharton/extension_full`; submission records are in `extension_full/slurm/submissions/`. Round 25 included a normalized-label repair. By the end, every phrase in the 500-filing pool had been processed.

The final state was 27,097 parents, 71,010 assignments and 1,020 action groups (`extension_full/output/500_taxonomy/parents_merged.csv`). Its `parent_source` takes 47 values: original_40, append_10, and 1000_1 through 1000_45.

## 5. Merge and label rewrite (20,334 parents)

The 27,097 parents went through multi-level similarity merging. Gemini 3.1 Flash-Lite then rewrote the canonical labels and scopes (tagged `gemini_all_historical_rewrite_2026-09-27`). The result has 20,334 parents (`extension_full/output/500_taxonomy/parents_after_rewrite.csv`, SHA-256 `9d3c5542…`). The mapping from the 27,097 parents is in `parent_similarity_lineage_after_gemini_high_confidence_rewrite.csv` in the same folder. The thresholds and prompts used for this step have no separate README.

## 6. Enrichment for industry coverage (21,713 parents, v1)

The 500-filing pool covered ICB industries unevenly, and 28 industries had no filings at all. The sample was therefore extended. For each ICB_new industry, at least max(2, ceil(10% × number of firms)) firms and ceil(5% × firm-years with a 10-K) reports were taken. This added 1,505 10-Ks, and phrases were extracted from them with GLM (`status/taxonomy_coverage_expansion_20261011/README.md`). The new set has 45,608 phrases (`extension_full/taxonomy_enrich/phrase_0_2_action.csv`).

For the new phrases, Gemini 3.1 Flash-Lite Batch generated an object and mechanism, from which 28,619 new parents were formed (code `codes/object_mechanism_v2_20261016/run.py`). Together with the 20,334 existing parents this gave 48,953 parents and 116,618 phrase records with their sources (71,010 existing plus 45,608 new). Merging identical labels first reduced the count to 48,877.

Every later merge used the same method. Labels were embedded with text-embedding-3-small; labels shorter than 4 words also carried up to 2 original sentences. Candidates were paired greedily by highest score into disjoint pairs. Gemini 3.1 Flash-Lite judged each pair 0/1 and, when it accepted a merge, named the merged parent. Merges were not applied transitively. The steps actually adopted, in order, were:

1. Functional-equivalence prompt at cosine ≥ 0.60, two rounds: 48,877 → 35,819 → 28,722.
2. Boundary prompt instead: 28,722 → 25,946 → 24,484. Lowering the threshold to cosine ≥ 0.50 then gave 22,278.
3. 6,876 overly broad parents were regrouped from their phrases alone, giving 22,858.
4. A further merge at cosine ≥ 0.70 gave 21,482, and one at cosine > 0.85 gave 21,392.
5. Manual revision by the user: overly broad parents were split, which temporarily raised the count to 30,904, and 11,868 phrases with too little information were excluded.
6. Several rounds of Gemini merging at the 0.70 and 0.60 thresholds gave 21,820. Manual review of 435 accepted merges gave 21,538.
7. Rolling back 55 merges of large parents gave 21,593. Rolling back 120 merges of broad parents gave 21,713.
8. All labels were rewritten into action + object form (17,427 changed), and 3 labels were corrected by hand.

The result was frozen on 2026-10-19 (SHA-256 `67487fe1…`). It is `reassign/taxonomy/final_taxonomy_enrich.csv`, and `full_run/taxonomy/taxonomy_v1_enrich_21713.csv` is a copy of the same file: 21,713 parent IDs and 21,552 distinct labels. This catalog was used for the phrase assignment in Part III. The step-by-step record is in `status/raise_from_phrase_work_status.md`, roughly lines 2040–2940.

## 7. Co-occurrence merging on v1 (v4, 19,414 parents; current version)

Phrase assignment and same-firm sentence refill (Part III) were first completed on v1. From the resulting phrase–parent pairs, co-occurrence of each pair of parents across firm-years was computed. Parent pairs with Jaccard ≥ 0.5 became merge candidates and were reviewed by the user and by models.

Merge standard: two parents are merged when they are the same class of activity, even if their scope differs, for example insurance products and annuity products, or investment advisory and investment management. The following stay separate:
- market versus sell, supply or distribute;
- buying versus selling direction, for example contracted power purchasing versus electricity supply;
- drug pipeline candidates versus marketed products;
- words that look the same but mean different things;
- electricity purchasing versus fuel purchasing;
- the various generic sales or distribution parents, kept apart from one another.

Large connected components were not merged wholesale, to avoid transitive drift.

v4 merge edges came from two sources. The first was the co-occurrence pairs approved above. The second was the v1→v2 merge pairs left by the October 21,713 → 19,587 label-only merge. That merge's catalog was not adopted, but its pairs were reused here as candidates. Sonnet re-judged each pair using the top 10 phrases of each parent; "uncertain" verdicts were re-judged strictly as yes or no, and 15 pairs the user checked manually were forced to no. A min-cut then removed edges so that no pair judged "no" ended up in the same connected component (129 edges cut). Each connected component became one parent. Labels were chosen by judgment: an existing member label if one covered the group concisely, otherwise a new short, verb-initial label. v1 IDs with identical labels were also merged. The result is 19,414 parents from 1,175 merge groups, 87 of which received new labels.

Files in `full_run/taxonomy/`: `taxonomy_v4_merged_from_v1.csv`, `map_v1_to_v4.csv`, `merge_groups_v4.csv`, `final_merge_edges_v1v2_rejudge.csv`, `final_cut_edges_for_connectivity.csv`, `v1_to_v2_pair_rejudge.csv`. Phrases were not reassigned under v4. The v1 assignments were mapped through `map_v1_to_v4.csv` (see Part III, step 7).

# Part III. Phrase Assignment

Assignment matches every activity phrase in an industry's 10-Ks against the fixed v1 catalog of 21,713 parents. It is multi-label and open-set: a phrase may get zero, one or many parents. The current results are the 160-industry matrix_3.8 release, its refill version, and the v4-merged version derived from it. The pipeline package is `user_instruction/` (entry point `scripts/parent32_workflow.py`, code in `code/parent32/`, stages `gpt-embedding → plan → glm → gemini-embedding → candidates → gemini → export`). Matrix rules are in `status/matrix_instruction.md`. The global pair export and later stages ran on PARCC under `/vast/projects/mtranc/wharton/gemini_pairs/` and `gemini_matrix/`.

## 0. Input

The input is the published DeepSeek phrase files from Part I (`phrase_mix_final/ds/`, located through `phrase_mix_final/_meta/latest/manifest.jsonl`). The final release admits only phrases whose extraction and review were both done natively by DeepSeek; GLM, GPT and Haiku sources are excluded (all source rows in the PARCC dataset manifests are `native_deepseek`, apart from 79 explicitly requested rescue rows). Every source row keeps its company ID, fiscal year, accession, original sentence and source hashes. A firm-year that was processed and has no confirmed parent is a valid observation. Failed calls and missing sources count as incomplete, never as negative.

## 1. Assignment units

Phrase text is whitespace-normalized and deduplicated on (phrase, context), where context is the original sentence. Phrases shorter than 4 words carry their original sentence as context; longer phrases are judged on the phrase alone. Each source row belongs to exactly one unit, and decisions on a unit are copied back to all its source rows.

## 2. Embedding recall

Units and parents are embedded with OpenAI text-embedding-3-small (1536 dimensions) and  gemini-embedding-2 (3072 dimensions). A parent is embedded through several views (label, scope, aliases), and a unit through its phrase and phrase+context views. The pair score is the maximum over views. 

Each unit ranks all parents and keeps those that are both in its top 1,000 and above the OpenAI  0.33 embedding score threshold.

## 3. Initial LLM screening (parent32)

Pairs that pass recall are grouped by parent: one parent and at most 32 phrases per request. The last group is not padded, and parents are never mixed in one request. The prompt (`prompts/glm_parent32_label_only.txt`) shows only the parent label and the list of phrases, with no scope, original sentence or similarity score. The model must return strict JSON `{"decisions":[0/1,…]}` with exactly one decision per phrase. In the final version the screener is local Qwen3.6-35B-A3B-NVFP4 (`MODEL='qwen36-35b-a3b-nvfp4'`), served with vLLM on PARCC B200 GPUs through the continuous screening queue `/vast/projects/mtranc/wharton/local_llm/continuous_screen_20261031/`; no GLM screening results are used, and every industry's production record states `all_Qwen_complete`. (The package's stage and prompt names still say "glm" because GLM was the original screener.) This screening was run against the 19,587-parent catalog, before the switch back to 21,713, which is why step 4 carries its results over only for unchanged parents. Requests that fail transport are retried without splitting the group. Requests that still fail are recorded as unresolved, never as 0, and block the next stage.

## 4. Candidate union

The candidate set for review is the union of four sources:
- Qwen positives, kept only for parent IDs that exist in both the 19,587 and 21,713 catalogs with an unchanged label (the 1,587 retired merged IDs are dropped);
- each unit's GPT top 30 parents over the full 21,713 catalog;
- each unit's Gemini top 30 parents over the full 21,713 catalog;
- for the 3,713 parents restored when moving from 19,587 back to 21,713, every GPT recall pair (top 1,000 and cosine > 0.33). Qwen never screened these parents, so their recall pairs go straight to Gemini review without screening.

Both top-30 lists bypass the 0.33 threshold, so pairs that recall or screening missed still reach review. The union is deduplicated without changing any screening decision. Identical (phrase, context) units shared by several source rows keep all of their source owners.

Scale in the 12 November production run (137 industries; PARCC `gemini_pairs/_pipeline/assignments/gemini31_38/_work/<industry>/dataset/dataset_manifest.json`): 708.5M candidate pairs in total, made up of 207.2M Qwen positives, 98.4M top-30 pairs and 459.7M recall pairs for the 3,713 restored parents (the three parts overlap). Roughly two thirds of the pairs sent to Gemini therefore never went through Qwen screening. The other 23 industries were run on 9 November under the same candidate policy (`gemini_matrix/_pipeline/matrix_3.8/_records/handoff_20261109/handoff.json`).

## 6. Two-direction Gemini review

Review runs through Gemini asynchronous Batch in two directions:
1. Parent direction. One parent is fixed (label only; the parent scope is not sent) and all of its candidate phrases are judged.
2. Phrase direction. Only pairs accepted in the parent direction are reviewed, with one phrase fixed against its candidate parents.

Each request holds at most 32 candidates, and the model returns a positional binary string with one digit per candidate. The original sentence is sent in both directions only for phrases with strictly fewer than 4 lexical words. Invalid responses go through repair passes (groups of 24, then 8, then 8, then single-pair retries), and unresolved pairs are never forced to 0. A pair is accepted only if both directions accept it. The first direction uses gemini-3.1-flash-lite and the second gemini-3.8-flash with thinkingLevel=low; both models are recorded in every industry manifest (`gemini_pairs/_pipeline/assignments/gemini31_38/by_industry/<industry>/manifest.json`). A pair rejected in review counts as completed without a match; transport failures stay unfinished. The paid Gemini and embedding usage is tracked in a shared USD budget ledger.

## 7. Export, refill, matrices and the v4 mapping

Export. Each industry writes `final/all_assigned.csv`, `source_parent_assignments.csv` and `validation.json`. All industries are then combined into one global pair table with schema `parent_id, parent_label, phrase_id, phrase, company_id, company_ticker, year, icb_new` (PARCC `gemini_pairs/_pipeline/global_pairs_20261115/export_pairs.py`). This is `full_run/matrix/matrix_3.8/full_pair.parquet`, with 32,049,561 rows.

Matrices. For each industry there is one workbook, with one sheet per firm plus a `firm year panel` sheet. A firm sheet has one row per exact parent label and one column per year; a cell is 1 if at least one completed assignment in that firm-year matches the label. The panel columns are:
- parents count;
- parents enter and parents exit, computed only between adjacent complete years;
- parents new to world, the number of labels whose earliest year in the cross-industry corpus is this year;
- distance to avg, the mean cosine distance to all other same-year firms in the industry. Firm vectors are built from the parent-label embeddings (gemini-embedding-2), IDF-weighted and centered within the industry.

Refill (removing LLM noise across years). Extraction and review are stochastic, so the same sentence can yield different phrases or parents in different years. For each firm, every source sentence with an accepted phrase is grouped with the union of parents accepted for it in any year (key: company ID and whitespace-normalized original sentence). The firm's final Item 1 of every year is split into sentences (spaCy sentencizer) and clauses (split at semicolons, colons, sentence ends, and commas before and/but/while/which/that/as/including). Wherever the sentence or clause appears verbatim in another year, all parents in its group are credited to that year, except when every dated action in the phrase lies before that year (`dated_actions`, counted as historical and excluded). Target years do not need to have the phrase extracted, so this also recovers phrases the extraction missed. Code: PARCC `matrix_refill_20261113/refill.py`. This raised hits from 11,403,929 to 15,991,815 (`matrix_3.8_refill`). The refill run (PARCC `matrix_refill_20261113`, `matrix_refill_20261116`) stored only label-level additions. `donors.py` later traced each addition back to the donor phrases behind it, adding 12,316,404 phrase rows. The refill pair table is `full_run/matrix/matrix_3.8_refill/full_pair.parquet`, with 44,365,965 rows.

v4 mapping. `build_pairs.py` maps the refill pair table through `map_v1_to_v4.csv` and collapses rows that become identical. `matrices.py` recomputes every industry workbook: labels of merged members are combined with OR; enter, exit, new-to-world and distance are recalculated; each workbook is checked cell by cell. `validate.py` checks both directions: the matrix hits must equal the unique (company, year, label) set of the pair table, and the v1 refill hits mapped through v1→v4 must equal the v4 hit set. The current output is `full_run/matrix/matrix_3.8_refill_v4merge/`: 160 workbooks and `full_pair.parquet` with 30,967,391 rows and 10,744,621 hits; validation passed. The PARCC work directory is `/vast/projects/mtranc/wharton/matrix_merge_v4_20261117/`, with local script copies in `full_run/taxonomy/_pipeline_code/`. Downstream analysis is documented in `WORKFLOW.md` in this folder.

# Known gaps in the record

Taxonomy discovery:
- No full record was found of the steps from 10,206 to 7,998 parents, or of the thresholds and prompts used to go from 27,097 to 20,334.

Phrase assignment:
- The production records for steps 3–6 are only on PARCC (`local_llm/continuous_screen_20261031/`, `gemini_pairs/_pipeline/assignments/gemini31_38/`, `gemini_matrix/_pipeline/matrix_3.8/_records/`); no local copy exists.
- `refill.py` exists only on PARCC (`matrix_refill_20261113`, `matrix_refill_20261116`).
- Parents new to world under v4 still uses the world memberships of the v1 catalog, mapped to v4.
