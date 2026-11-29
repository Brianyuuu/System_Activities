# Item 1 activities network — status

Last updated: 2026-11-29

Project root: `/Users/brian/Dropbox/Wharton/SystemAct/full_run/fit/full_mapping/` (all paths below are relative to it unless stated).

## 0. Current version and archive (2026-11-29)

**Used in the report:** `full_run/overleaf_item1`, Section 7 "Activities Network", **v4 only** (Gemini 3.8 Flash
label prompt, 100-word rule). It uses:
- text: `paper/network_section_v4.tex` (edit here; `analysis_primary/codes/build_overleaf_item1.py` copies it to `overleaf_item1/sections/network.tex`);
- figures: `v4_w100/paper/{LUV_2005,LUV_2015,LUV_2025,DAL_2015,DIS_2015,NFLX_2015}.png`.

**Kept (current v4 pipeline; everything else is in `archive/`):**
- `code/` - core, build_map, luv_years, diagnose, build_groups, gemini_call, gemini_judge (prompt constants only), w100_judge, gemini_names, plot;
- `raw_text_mapping/` - `src/` (Item 1 text, pairs), `maps/` (phrase -> sentence maps), `LUV/ DAL/ DIS/ NFLX/` (2015 inputs from `diagnose.py`: item1_clean, sentences, _map_with_sentence_no);
- `luv_compare/data/LUV{2005,2015,2025}/` - LUV-year inputs from `luv_years.py` (same three files + pairs);
- `v4_w100/` - prompt, labels, data, group names, full-size and paper figures; `paper/network_section_v4.tex`.

Since 2026-11-29 the v4 pipeline no longer reads any breadth output: `w100_judge.py` computes the 100-word bridge
list itself (identical to the old breadth-run lists and to `v4_w100/labels.csv` for all six firm-years), and
`build_groups.py` reads `archive/parent_breadth.csv` only if present (adds the descriptive `firm_share` column).
Rerunning `build_groups.py --v4 --w100` reproduces all 36 `v4_w100/data` tables exactly. `plot.py` is not
deterministic across runs (two runs on identical inputs give different layouts), so the paper figures in
`v4_w100/paper/` are the 2026-11-23 originals; do not regenerate them unless the layout is meant to change.

**Archived in `archive/` (not used by the report; original folder names kept):**
- `v2_w100/` - v2 (Sonnet 2.0 strategy prompt) labels, data, figures; removed from the report 2026-11-25;
- `{sonnet,sonnet3,union}_version/` (45-word) and `{sonnet,sonnet3,union,manual}_version_w100/` - earlier judges;
- `manual_judge/`, `sonnet_judge_v3/`, `group_names/`, `luv_compare/{gemini,sonnet2,v4,w100}/`, `gemini_judge_4/{LUV,DAL,DIS,NFLX}/` - earlier labels, names, LUV-year comparisons;
- `network/`, `network_plot/`, `_archive_core/`, `clean_check/`, `10k_md/` - first LUV 2015 network, older figures, early checks;
- `v4_w100_extras/` - Leiden community view and fit metrics (exploratory, `archive/code/community.py`, `plot_comm.py`, `fit_net_metrics.py`);
- `breadth_version_w100/`, `parent_breadth.csv`, `breadth_45word/{LUV,DAL,DIS,NFLX}/` - breadth judge (firm share < 15%) outputs, 100-word and 45-word;
- `luv_compare/data/LUV20xx/{breadth,breadth_w100,gs2,gs2_w100,gv4,gv4_w100}/` - LUV-year outputs of the non-v4 judges;
- `gemini_judge_4/` - Gemini v4 judging of the 45-word bridges, and the original copy of `v4_prompt.txt` (identical to `v4_w100/v4_prompt.txt`);
- `root_files/` - early graph/segment/diagnostic CSVs from the project root;
- `paper/network_section_v2_v4.tex` - the v2 + v4 section used by the old `full_run/overleaf` report.

Running `build_groups.py` / `plot.py` / `gemini_names.py` with the archived judges (breadth default, `--sonnet --union --sonnet3 --manual --gv4 --gs2 --v2`) now fails
because their inputs moved to `archive/`; move the folder back first if needed. Sections 3-8 below describe the full history.

## 1. Scope

Parent co-location networks built from the Item 1 (Business) section of the 10-K.

| Firm-year | Accession | Pseudo-ticker in code |
|---|---|---|
| Southwest Airlines (LUV) FY2005 | 0000950134-06-001553 | `LUV2005` |
| Southwest Airlines (LUV) FY2015 | 0000092380-16-000175 | `LUV2015` (same text as `LUV`) |
| Southwest Airlines (LUV) FY2025 | 0000092380-26-000004 | `LUV2025` |
| Delta Air Lines (DAL) FY2015 | — | `DAL` |
| Walt Disney (DIS) FY2015 | — | `DIS` |
| Netflix (NFLX) FY2015 | — | `NFLX` |

Sources for the LUV years:
- Line-structured Item 1 markdown from PARCC: `/vast/projects/mtranc/wharton/phrase_glm_20260928/10k/outputs/batches/20260928_airlines_glm/item1/R1000E01535/{year}/{acc}_item1.md`. Local copies are in `src/`.
- Phrase→parent maps are built with `code/build_map.py` from the PARCC `phrase_mix_final` data set, `gemini_pairs/airlines/R1000C004181/pairs.csv.gz` and `map_v1_to_v4.csv`. The local copies of the last two match PARCC by sha.
- No newer 10-K, phrase or sentence-mapping files exist on PARCC (checked 2026-11-22).

Item 1 length (raw / cleaned):

| Firm-year | Characters (raw / cleaned) | Words (raw / cleaned) |
|---|---|---|
| LUV 2005 | 25,265 / 23,995 | 3,726 / 3,539 |
| LUV 2015 | 72,296 / 69,864 | 10,716 / 10,311 |
| LUV 2025 | 104,088 / 101,040 | 15,162 / 14,639 |

## 2. Pipeline

### 2.1 Text cleaning and sentence location
- Item 1 is cleaned **by deletion only**: tables, page numbers, "Table of Contents" lines and ®/SM/TM marks are removed (`core.clean`, `core.tables`).
- Firm-specific table and heading rules live in `core.tables` and `core.headings`. The LUV 2005 and 2025 rules were added this round; LUV2015 headings are identical to LUV.
- Every mapped `original_sentence` is located in the raw and cleaned text (`core.locate`). Each sentence gets:
  - start and end word indices in the cleaned text (`c_wstart`, `c_wend`);
  - its subsection (the nearest preceding heading);
  - a sentence-unit index (`c_real`).
- A "word" is a whitespace-delimited token (`\S+`).

### 2.2 Sentence links (two rules)

The word gap between two sentences is `max(0, start_j − end_i)` on the cleaned text: the number of words strictly between them. All words in between count, including words of other mapped sentences.

| Rule | Two mapped sentences are linked if… | Status |
|---|---|---|
| **Original (45-word)** | gap ≤ 45 words, OR same subsection and ≤ 3 sentence units apart | used by the earlier 2015 versions (breadth / sonnet / union / sonnet3 / manual) and the first LUV-year runs |
| **100-word (`--w100`)** | gap ≤ 100 *counted* words; no subsection rule | **current** |

Under the 100-word rule, a token is not counted if it contains a digit, or if it lies inside a place-name match (`core.drop_tokens`, `core.filtered_word_pos`). Place names come from:
- US cities with population ≥ 15,000 (GeoNames via `geonamescache`, 3,407 cities), plus "New York";
- US states and countries (`pycountry`);
- minus a stop list of words and brand names (`core.GEO_STOP`): Airport, Republic, Union, Mobile, Monroe, Alliance, Vista, Liberty, University, …

These rules drop 2–4% of tokens. Airport names (Love Field, Hobby) are not in the gazetteer and are still counted.

Why 100 words with no subsection rule:
- The subsection rule only ever linked pairs 52–99 words apart, so at 100 words it adds nothing in any firm-year.
- 300 words collapses the network: DIS 3 segments, NFLX 1. 300 words is not usable as a hard threshold.
- Digit/place filtering alone barely changes the 45-word results: it changes one segment count at most.

Segment counts by threshold (subsection rule included; identical without it at ≥ 100 words):

| Firm-year | 45 + sub. | 45 only | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|
| LUV 2005 | 10 | 11 | 7 | 5 | 4 | 3 |
| LUV 2015 | 21 | 25 | 15 | 11 | 10 | 7 |
| LUV 2025 | 33 | 38 | 20 | 13 | 12 | 9 |
| DAL 2015 | 17 | 17 | 9 | 6 | 5 | 4 |
| DIS 2015 | 38 | 42 | 18 | 8 | 5 | 3 |
| NFLX 2015 | 4 | 6 | 4 | 3 | 3 | 1 |

(The 100 column is without digit/place filtering. With filtering, the counts are LUV 6 / 15 / 20, DAL 8, DIS 17, NFLX 4.)

### 2.3 Segments, bridges, groups (`code/build_groups.py`)
- **Segment**: a connected component of sentence links. Links chain, so a segment can be long.
- **Bridge**: a parent that appears in ≥ 2 segments.
- **Specific bridge**: stays one node and joins its segments into one group.
- **General bridge**: split into one node per segment (`parent@seg`).
- **Group**: a connected component of the parent network. Single-segment groups are drawn grey as "islands".
- Under the 100-word rule, every link from the old rule is still present, so new segments are unions of old ones and the bridge set is a subset of the old one. Old labels can therefore be reused.

### 2.4 Edge weights (`code/plot.py`, graph construction)

Weight between nodes u and v:
- **+2** for every sentence that contains both u and v;
- **+1** for every linked sentence pair (a, b) with u in a and v in b.
  - Both directions count: if u and v are both in a and in b, the pair adds +2.
  - "Linked" means any pair within the threshold, not only adjacent sentences.

A parent counts once per sentence, even when several phrases map to it. DAL averages 18.7 phrases and 9.8 nodes per sentence.

Properties:
- The weight is almost purely a frequency count. A 0-word gap and a 95-word gap both add +1.
- The weight grows roughly quadratically with the length of a dense run: n mutually close sentences give n(n−1)/2 links.
- The distribution is very skewed. DAL v4 has 7,709 edges: 4,328 with weight 1, 2,312 with weight 2, and a maximum of 31 (`form strategic partnerships@2` – `manage airline alliances@2`, i.e. 6 shared sentences ×2 = 12, plus 19 from linked pairs).

### 2.5 Drawing (`code/plot.py`)
- **Line width**: weight capped at 6.
  - Edges touching a specific bridge are coloured: lw = (0.3 + 0.08w)(0.5 + 0.5s).
  - Other edges are grey: lw = (0.2 + 0.05w)(0.5 + 0.5s).
  - s = min(1, √(120/n)) for a group of n nodes.
  - In practice width barely varies (≈0.38 vs 0.78 pt). Colour (touches a specific bridge or not) carries more information.
- **Line length**: Kamada–Kawai layout with distance = 1/weight, then a spring layout.
  - Groups with ≤ 120 nodes use the weights (60 iterations).
  - Groups with > 120 nodes ignore the weights (`weight=None`, 400 iterations). Lengths in large cores therefore reflect topology, not weight.
  - Each group is rescaled by its size (radius ≈ 0.15√n) and packed. Distances between groups, and lengths across groups, are not comparable.
- **Node size** scales with degree.
- **Specific bridges** have a black ring and a label "(n)", where n is the number of segments.
- **`--paper` mode**:
  - fixed 10-inch width, no header text;
  - larger fonts (labels 9 pt, group names 13 / 10 pt);
  - only the 12 specific bridges spanning the most segments (ties broken by degree) are labelled;
  - labels that collide are moved to farther spots with leader lines;
  - output at 300 dpi to `{v}_w100/paper/`.

## 3. Bridge judges (specific vs general)

| Version | Specific if… | Labels |
|---|---|---|
| breadth | parent used by < 15% of all 2,494 firms | `parent_breadth.csv` |
| sonnet (Sonnet 2.0) | Sonnet judges the firm's text under the bridge as strategic | original file `sonnet_judge/sonnet_strategy_labels.csv` is **missing**; `build_groups.py` falls back to column `s2` of `sonnet_judge_v3/compare_union_vs_sonnet3.csv` (same labels) |
| union | breadth OR sonnet | derived |
| sonnet3 | Sonnet 3.0 labels the parent SPECIFIC | `sonnet_judge_v3/sonnet3_labels.csv` |
| manual | user's hand labels (248 bridges, 2015 firms) | `manual_judge/manual_labels.csv` |
| gv4 / gs2 | Gemini 3.8 Flash with the v4 / Sonnet 2.0 prompt, on the **45-word** bridges of the LUV years | `luv_compare/gemini/{gv4,gs2}_labels.csv` |
| **v4** | Gemini 3.8 Flash, `gemini_judge_4/v4_prompt.txt`: the label names a concrete mechanism (1 = SPECIFIC) | `v4_w100/labels.csv` |
| **v2** | Gemini 3.8 Flash, Sonnet 2.0 strategy prompt: strategic = specific | `v2_w100/labels.csv` (+ confidence, reason) |

How v2 and v4 are run (`code/w100_judge.py`):
- They judge the **100-word-rule bridges**, with one API call per firm-year (6 firm-years × 2 prompts).
- Only the firm name, fiscal year, line count and I/O wording are adapted; the judging text is verbatim.
- Gemini is called over REST (`code/gemini_call.py`). The key is read from the env var `GEMINI_API_KEY` and is never printed.
- Each `{v}_w100/` folder holds:
  - the template prompt (`v4_prompt.txt` / `v2_prompt.txt`);
  - the filled prompt per firm-year (`prompts/`);
  - the raw model output (`raw/`);
  - `labels.csv`.

## 4. Current results (100-word rule)

| Firm-year | Mapped sent. | Segments | Bridges | v2 specific | v2 groups | v4 specific | v4 groups |
|---|---|---|---|---|---|---|---|
| LUV 2005 | 24 | 6 | 7 | 7 | 4 | 3 | 5 |
| LUV 2015 | 73 | 15 | 26 | 14 | 9 | 11 | 9 |
| LUV 2025 | 112 | 20 | 80 | 70 | 6 | 32 | 7 |
| DAL 2015 | 46 | 8 | 31 | 28 | 1 | 13 | 3 |
| DIS 2015 | 123 | 17 | 144 | 142 | 3 | 78 | 3 |
| NFLX 2015 | 9 | 4 | 3 | 3 | 3 | 2 | 3 |

Share of mapped sentences in the largest group:
- v2: LUV 0.54 / 0.53 / 0.94; DAL 1.00; DIS 0.98; NFLX 0.67.
- v4: LUV 0.29 / 0.75 / 0.92; DAL 0.70; DIS 0.98; NFLX 0.67.

Findings:
- **v2 (strategy prompt) is too permissive.** It labels nearly every bridge specific (DIS 142/144), so most segments merge into one core.
- **DAL is the clearest contrast**, and the Monroe refinery (segments 3 and 8) is always one unit, joined by `operate oil refineries`, which every version labels specific.
  - v4, breadth, sonnet3 and manual keep it as a separate group: "fuel supply, Monroe refinery, CRAF".
  - v2, sonnet and union merge it into the airline core. The merge goes through six generic bridges (operate facilities, operate infrastructure, manage contracts, own assets, own subsidiaries, participate in resource-coordination agreements); five of them are used by > 50% of firms.
- **DIS and NFLX** have the same structure under v2 and v4. There the 100-word rule, not the labels, determines the groups.
- **LUV over time (v4).** The core grows from point-to-point low-fare service (2005) to a broad commercial core in 2025: fare products, loyalty and card rewards, alliances, travel packages, onboard amenities. The 2025 islands are Boeing MAX delivery amendments, aircraft modifications, remediation, data protection, AI governance and insurance.

Group names are written by Gemini 3.8 Flash from each group's sentences (`code/gemini_names.py` → `{v}_w100/group_names.csv`).

## 5. Outputs

| What | Where |
|---|---|
| v4 / v2 full-size figures | `v4_w100/`, `v2_w100/`: `LUV_{2005,2015,2025}.png`, `{DAL,DIS,NFLX}_2015.png` |
| v4 / v2 paper panels | `v4_w100/paper/`, `v2_w100/paper/` |
| v4 / v2 tables | `{v}_w100/data/{tk}/` (s_p_P_mapping, sentences, segments, bridges, groups, sentence_links) |
| Other 100-word versions (tables) | `{breadth,sonnet,union,sonnet3,manual}_version_w100/{tk}/`; LUV years in `luv_compare/data/{tk}/{judge}_w100/` |
| Manual 100-word figures | `network_plot/manual_version_w100/` |
| LUV-year figures, Gemini gv4 / gs2 | 45-word: `luv_compare/v4/`, `luv_compare/sonnet2/`; 100-word: `luv_compare/w100/` |
| Earlier 2015 figures (45-word) | `network_plot/{manual_version, sonnet_version, sonnet3_version, union_version_1, union_version_2, plot}/` |
| Judged-parent list, Sonnet 3 comparison | `sonnet_judge_v3/judged_parents.txt`, `sonnet_judge_v3/compare_union_vs_sonnet3.csv` |

### Paper (Overleaf)
- **Current:** Section 7 of `full_run/overleaf_item1`, text `paper/network_section_v4.tex` (construction paragraph,
  network table, LUV / DAL bullets, one landscape page per firm-year), figures `v4_w100/paper/*.png`.
  Built by `full_run/analysis_primary/codes/build_overleaf_item1.py`; see `full_run/status/WORKFLOW.md`.
  Edit the section in `paper/network_section_v4.tex`, never in `overleaf_item1/main.tex` or `sections/`, which are overwritten.
- **Old (archived):** Section 5 of `full_run/overleaf` used `archive/paper/network_section_v2_v4.tex` (v2 and v4) via
  the archived `analysis_primary/codes/archive/overleaf_v1/build_overleaf.py`.
- `pdflscape` is used when available (Overleaf), with `lscape` as fallback. Local TeX lacks `pdflscape`, so in the local preview the landscape pages appear sideways.

## 6. Code (`code/`)

| File | Role |
|---|---|
| `core.py` | cleaning, tables, headings, sentence location, gaps, segments, groups, `DATA(tk)`, digit/place filter |
| `build_map.py` | phrase → parent map per firm-year (LUV years via `YEAR` / `SHEET`) |
| `luv_years.py` | builds LUV 2005/2015/2025 inputs under `luv_compare/data/{tk}/` |
| `build_groups.py` | segments/bridges/groups. Flags: `--w100`; judges `--sonnet --union --sonnet3 --manual --gv4 --gs2 --v2 --v4` (default breadth) |
| `gemini_call.py` | Gemini 3.8 Flash REST client (retries on 429/500/503) |
| `gemini_judge.py` | gv4 / gs2 judging of LUV-year 45-word bridges |
| `w100_judge.py` | v4 / v2 judging of 100-word bridges, all six firm-years |
| `gemini_names.py` | group names (`gv4 gs2 manual v2 v4`, optional `--w100`) |
| `plot.py` | figures. Same judge flags plus `--w100`, `--paper` |

Typical rebuild for v4:
```
python3 code/w100_judge.py v4
python3 code/build_groups.py LUV2005 LUV2015 LUV2025 DAL DIS NFLX --v4 --w100
python3 code/gemini_names.py v4
python3 code/plot.py LUV2005 LUV2015 LUV2025 DAL DIS NFLX --v4 --w100           # full-size
python3 code/plot.py LUV2005 LUV2015 LUV2025 DAL DIS NFLX --v4 --w100 --paper   # paper panels
python3 ../../analysis_primary/codes/build_overleaf_item1.py
```

## 7. Known issues

- **Missing folders.** `manual_version/` (45-word manual tables) and `sonnet_judge/` (original Sonnet 2.0 labels) are no longer on disk; their figures remain under `network_plot/`.
  - `python3 code/build_groups.py LUV DAL DIS NFLX --manual` regenerates the manual tables.
  - The Sonnet 2.0 labels survive as column `s2` in `sonnet_judge_v3/compare_union_vs_sonnet3.csv`.
- **Group-name source.** The manual-version 45-word figures say "Group names written by Sonnet".
- **Layout gaps in the paper.** In Section 5, one page holds only the DAL bullet of 5.1, and the 5.2 text fills only half a page.

## 8. Open options (not started)

- **Distance-decay edge weights**: replace "+1 per linked pair" with exp(−d/λ) (λ ≈ 45 words, d = counted-word gap), optionally with a cap or normalisation so long dense paragraphs do not dominate. Then either:
  - keep the current groups and change only the edge weights; or
  - detect groups with Leiden/Louvain on the weighted graph.
- **Layout**: use the weights for large groups and widen the line-width range, so that length and width carry information.
- **v2 prompt**: tighten it, since it labels nearly all bridges specific.
- **Unanswered earlier offers**: revise the triviality-based judging prompt; make union the default 2015 version.
