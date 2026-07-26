# Project Code Organization

This document explains how the current Dimensions project is organized from raw data construction through the advisor-updated analyses. It is intended to help consolidate the full codebase without losing the logic of earlier exploratory scripts.

All paths are resolved from the repository root. The project can therefore be
cloned to any directory without editing source files.

Current subdirectories:

- `input/`: source or manually supplied inputs.
- `scripts/`: all analysis and data-processing scripts.
- `output/`: generated tables, panels, figures, memos, and summaries.

---

## 1. Current Project Story

The project studies how grant disruption affects researchers along two dimensions:

1. **Productivity**: annual publication counts after grant disruption.
2. **Research direction**: whether researchers keep working on prior 4-digit Dimensions topics, pivot to new topics, or reduce topic diversity.

The advisor-updated v3 group vocabulary is:

- `Cancelled`: permanently cancelled grants only (`cancelled_permanent_strict`).
- `Reinstated`: all grants that ultimately recovered funding (freeze-only
  unfrozen + cancel-then-reinstated).
- `Still Frozen`: grants still frozen at the time of classification; these are
  too few and unresolved, so they are excluded from main causal specifications.

The current main empirical panel is:

- `output/did_panel_long_schemeA_keepTreatedCleanPair.csv`

The current key ID bridge is:

- `output/did_investigator_anchor_table.csv`

---

## 2. End-to-End Data Flow

```mermaid
flowchart TD
    rawGrantData["Raw grant records"] --> treatedPI["Treated PI roster"]
    rawPublicationData["Dimensions publications"] --> publicationMaster["Enriched publication master"]
    treatedPI --> matching["Treated-control matching"]
    matching --> anchorTable["Investigator anchor table"]
    anchorTable --> panel["Researcher-year DiD panel"]
    publicationMaster --> panel
    panel --> productivity["Productivity analyses"]
    panel --> intensity["Amount and intensity analyses"]
    panel --> freezeGroups["Cancelled/Reinstated/Still Frozen analyses"]
    panel --> heterogeneity["Heterogeneity analyses"]
    publicationMaster --> topics["Research direction analyses"]
    freezeGroups --> currentPack["Advisor-updated final pack"]
    heterogeneity --> currentPack
    topics --> currentPack
```

---

## 3. Phase Map

### Phase 1: Publication Data Fetching and Enrichment

Purpose: build the publication-level master file used for annual publication counts and topic outcomes.

Representative scripts:

- `scripts/run_dimensions_full_resumable.py`
- `scripts/did_02_fetch_publications_for_matched_researchers.py`
- `scripts/did_02b_enrich_publication_abstracts.py`
- `scripts/did_02c_enrich_publication_categories.py`
- `scripts/did_02d_merge_publication_flags.py`
- `scripts/did_02e_audit_enriched_master.py`

Key output:

- `output/did_publications_enriched_master.csv`

Notes:

- This is the main publication file for both `pub_count` and 4-digit topic measures.
- Tasks involving Semantic Scholar should use the local environment variable workflow and should never store API keys in the repository.

### Phase 2: PI Roster, Controls, Matching, and Panel Build

Purpose: create treated/control researcher pairs and the researcher-year panel.

Representative scripts:

- `scripts/enrich_treated_pi_names_from_official.py`
- `scripts/rebuild_true_pi_level_with_copis.py`
- `scripts/build_control_top2_sameyear.py`
- `scripts/build_control_oldlogic_with_enriched_treated.py`
- `scripts/rebuild_control_oldlogic_from_official_treated.py`
- `scripts/did_01_build_investigator_anchor_table.py`
- `scripts/did_03_build_panel.py`
- `scripts/did_03b_filter_schemeA_nooverlap.py`

Key outputs:

- `output/did_investigator_anchor_table.csv`
- `output/did_panel_long_schemeA_keepTreatedCleanPair.csv`

Notes:

- `observable_flag == 1` is the current analysis filter used by the advisor-updated scripts.
- `pair_id` is the main clustering and matching unit.

### Phase 3: Baseline Productivity and Event-Study

Purpose: estimate whether disrupted treated researchers experience publication declines relative to matched controls.

Representative scripts:

- `scripts/did_04_event_study_regression.py`
- `scripts/did_04b_intensity_did.py`
- `scripts/did_05_plot_event_study.py`
- `scripts/did_05b_plot_treated_control_comparison.py`
- `scripts/did_05c_plot_parallel_trend_divergence.py`
- `scripts/did_05d_plot_monthly_pre6_posttoday.py`
- `scripts/did_05e_plot_did_and_ppml.py`
- `scripts/did_05f_make_project_did_schematic.py`
- `scripts/did_05g_real_data_did_style_plot.py`
- `scripts/did_05h_plot_baseline_adjusted_monthly.py`
- `scripts/did_05i_plot_monthly_gap_ci_n.py`
- `scripts/did_05j_make_clear_trend_plots.py`
- `scripts/did_06_make_report_visuals.py`
- `scripts/did_06b_make_nooverlap_report_visuals.py`

Known result from earlier memo:

- Binary cancellation baseline remains negative, approximately `beta = -0.521`, `p = 0.001`.

### Phase 4: Funding Amount and Intensity

Purpose: measure whether treatment size matters, using cancelled dollars, remaining dollars, and portfolio share measures.

Representative scripts:

- `scripts/did_07_build_treatment_intensity.py`
- `scripts/did_08_fetch_researcher_grants.py`
- `scripts/did_08b_merge_cut_shares.py`
- `scripts/did_08c_fetch_researcher_federal_grants.py`
- `scripts/did_09_build_pi_characteristics.py`
- `scripts/did_11_make_intensity_report.py`

Key outputs:

- `output/did_intensity_report.md`
- `output/did_pi_characteristics.csv`

Current headline from `did_intensity_report.md`:

- Higher cancellation intensity generally predicts larger productivity decline.
- Log amount measures are cleaner headline results than raw dollar z-scores because they are less outlier-sensitive.

### Phase 5: Mid-July Mentor Questions

Purpose: answer the first round of mentor questions on freeze vs cancel, prestige heterogeneity, and early topic direction.

Representative scripts:

- `scripts/did_12_freeze_cancel_analysis.py`
- `scripts/did_13_prestige_heterogeneity.py`
- `scripts/did_14_topic_direction_mvp.py`
- `scripts/did_15_build_midjuly_memo.py`

Key output:

- `output/mid_july_result_memo.md`

Important earlier results:

- Cancellation effect was more negative than freeze-only in the pooled model.
- Wald test for equality was significant.
- Topic diversity and pivot measures showed little short-run evidence of broad portfolio reorientation.

### Phase 6: Topic Mechanisms and Policy Direction Expansion

Purpose: expand topic analyses beyond the first MVP, including topic demand, treated-control topic overlap, funding-channel proxies, and policy-direction validation.

Representative scripts:

- `scripts/did_16_topic_bridge_demand.py`
- `scripts/did_17_program_topic_mapping_v1.py`
- `scripts/did_18_program_targeted_demand.py`
- `scripts/did_19_topic_demand_sensitivity.py`
- `scripts/did_20_topic_pivot_mechanism.py`
- `scripts/did_21_topic_pivot_robustness.py`
- `scripts/did_22_program_topic_treated_control_overlap.py`
- `scripts/did_23_program_targeted_demand_staggered.py`
- `scripts/did_24_topic_funding_channel_proxy.py`
- `scripts/did_25_build_topic_completion_pack.py`
- `scripts/did_26_all_directions_topic_demand.py`
- `scripts/did_27_policy_direction_mapping_full.py`
- `scripts/did_28_prepare_direction_validation_sample.py`
- `scripts/did_28_autofill_manual_proxy.py`
- `scripts/did_28_score_direction_validation.py`
- `scripts/did_29_topic_funding_channel_strictish.py`

Key output:

- `output/topic_remaining_tasks_completion_memo.md`

Important interpretation:

- Short-run evidence is more consistent with contraction in prior-topic activity than clear pivoting to new topics.
- Topic-level demand findings are useful but more exploratory and sensitive to topic definition choices.

### Phase 7: Advisor-Updated Current Pipeline

Purpose: implement the July advisor update with cleaner group vocabulary and cleaner dosage/topic designs.

Canonical scripts:

- `scripts/did_30_group_proportions.py`
- `scripts/did_31_main_effects_cancel_vs_reinstated.py`
- `scripts/did_32_reinstated_freeze_length_weeks.py`
- `scripts/did_33_cancel_vs_reinstated_ztest.py`
- `scripts/did_34_topic_prepost_portfolio.py`
- `scripts/did_35_heterogeneity_extension.py`
- `scripts/did_37_build_no_preprint_panel.py`

Detailed walkthrough:

- `output/did_36_full_logic_and_computation_walkthrough_cn.md`

Current outputs:

- `output/did_30_group_proportions.csv`
- `output/did_30_group_proportions_summary.json`
- `output/did_31_main_effects_table.csv`
- `output/did_31_main_effects_summary.json`
- `output/did_32_reinstated_freeze_length_weeks_table.csv`
- `output/did_32_reinstated_freeze_length_weeks_summary.json`
- `output/did_33_cancel_vs_reinstated_ztest.json`
- `output/did_34_topic_prepost_panel.csv`
- `output/did_34_topic_prepost_effects.csv`
- `output/did_34_topic_prepost_summary.json`
- `output/did_35_heterogeneity_extension_table.csv`
- `output/did_35_heterogeneity_extension_summary.json`

---

## 4. Current Main Findings

### Group Proportions (v3)

From `did_30`:

- Raw treated grants:
  - `Reinstated`: 4806
  - `Cancelled`: 2480
  - `Still Frozen`: 16
- Matched analysis pairs:
  - `Reinstated`: 1673 pairs
  - `Cancelled`: 491 pairs
  - `Still Frozen`: 7 pairs

### Main Productivity Effects (v3 primary run)

From `did_31`:

- Pooled pair-FE model:
  - `cancel_post`: `-1.0209` (p=`0.019`)
  - `reinstated_post`: `+0.1850` (p=`0.598`)
- Pooled Wald test:
  - Difference is `-1.2060`.
  - p-value is `0.0094`.
  - Interpretation: cancellation is significantly more negative than reinstatement in this primary specification.

Separate-sample pair-FE estimates:

- Cancelled-only: `-1.1392`, significant.
- Reinstated-only: `+0.2177`, not significant.

Identification caveat:
- Event-time support is currently limited to `k=-3,-2,-1,0`.
- Pair-FE cancelled pre-trend joint test rejects strict zero at p=`0.025`.

### Separate-Estimate Z-Test

From `did_33`:

- Difference: about `-0.312`.
- p-value: about `0.314`.
- Interpretation: direction is the same as pooled Wald, but the separate z-test is not significant.
- Use as a supplement, not the primary test, because it ignores cross-model covariance.

### Reinstated-Only Freeze Length

From `did_32`:

- Unit: weeks.
- Sample: `Reinstated` only.
- Main dose-only result is not significant.
- Interpretation: current evidence does not show a clean linear dose-response where longer reinstated freezes clearly imply lower productivity.

### Research Direction

From `did_34`:

- Design: pre window `k=-3,-2`; post window `k>=0`.
- Metrics:
  - change in number of 4-digit topics
  - change in Simpson's Diversity Index
  - overlap with former topics
- Current results do not show strong significant treated-control differences in this simplified pre/post portfolio design.

### Heterogeneity

From `did_35`:

- Estimated moderators:
  - `is_r1`
  - `usnews_top20`
  - `usnews_top50`
  - `usnews_ranked_any`
  - `junior`
- Race/gender heterogeneity is not estimated yet because the current `did_pi_characteristics.csv` file does not contain `gender`, `sex`, `race`, or `ethnicity` columns.

---

## 5. Proposed Clean Folder Layout

The scripts remain flat to preserve familiar command names and avoid a
result-changing migration. Shared paths, group definitions, and compact model
helpers now live in `project_paths.py` and `did_common.py`.

```text
Dimensions/
  README.md
  PROJECT_CODE_ORGANIZATION.md
  input/
  output/
  scripts/
    01_data_build/
    02_panel_build/
    03_productivity_effects/
    04_intensity/
    05_freeze_reinstated_cancelled/
    06_heterogeneity/
    07_research_direction/
    08_reports/
    archive/
```

Suggested mapping:

### `scripts/01_data_build/`

- `run_dimensions_full_resumable.py`
- `did_02_fetch_publications_for_matched_researchers.py`
- `did_02b_enrich_publication_abstracts.py`
- `did_02c_enrich_publication_categories.py`
- `did_02d_merge_publication_flags.py`
- `did_02e_audit_enriched_master.py`

### `scripts/02_panel_build/`

- `enrich_treated_pi_names_from_official.py`
- `rebuild_true_pi_level_with_copis.py`
- `build_control_top2_sameyear.py`
- `build_control_oldlogic_with_enriched_treated.py`
- `rebuild_control_oldlogic_from_official_treated.py`
- `did_01_build_investigator_anchor_table.py`
- `did_03_build_panel.py`
- `did_03b_filter_schemeA_nooverlap.py`

### `scripts/03_productivity_effects/`

- `did_04_event_study_regression.py`
- `did_04b_intensity_did.py`
- `did_05*.py`
- `did_06*.py`

### `scripts/04_intensity/`

- `did_07_build_treatment_intensity.py`
- `did_08_fetch_researcher_grants.py`
- `did_08b_merge_cut_shares.py`
- `did_08c_fetch_researcher_federal_grants.py`
- `did_09_build_pi_characteristics.py`
- `did_11_make_intensity_report.py`

### `scripts/05_freeze_reinstated_cancelled/`

- `did_12_freeze_cancel_analysis.py`
- `did_30_group_proportions.py`
- `did_31_main_effects_cancel_vs_reinstated.py`
- `did_32_reinstated_freeze_length_weeks.py`
- `did_33_cancel_vs_reinstated_ztest.py`

### `scripts/06_heterogeneity/`

- `did_13_prestige_heterogeneity.py`
- `did_35_heterogeneity_extension.py`

### `scripts/07_research_direction/`

- `did_10_topic_coverage_gap.py`
- `did_14_topic_direction_mvp.py`
- `did_16_topic_bridge_demand.py`
- `did_17_program_topic_mapping_v1.py`
- `did_18_program_targeted_demand.py`
- `did_19_topic_demand_sensitivity.py`
- `did_20_topic_pivot_mechanism.py`
- `did_21_topic_pivot_robustness.py`
- `did_22_program_topic_treated_control_overlap.py`
- `did_23_program_targeted_demand_staggered.py`
- `did_24_topic_funding_channel_proxy.py`
- `did_26_all_directions_topic_demand.py`
- `did_27_policy_direction_mapping_full.py`
- `did_28*.py`
- `did_29_topic_funding_channel_strictish.py`
- `did_34_topic_prepost_portfolio.py`

### `scripts/08_reports/`

- `did_15_build_midjuly_memo.py`
- `did_25_build_topic_completion_pack.py`
- `make_lab_presentation.py`
- `style_lab_presentation.py`

### `scripts/archive/`

Use this for older control-building variants or exploratory plot scripts once a canonical replacement is confirmed.

Do not move files into this proposed layout without updating imports and
re-running the output-equivalence checks.

---

## 6. Canonical vs Legacy/Exploratory

### Current Canonical Scripts

These should be treated as the current advisor-facing pipeline:

- `scripts/did_30_group_proportions.py`
- `scripts/did_31_main_effects_cancel_vs_reinstated.py`
- `scripts/did_32_reinstated_freeze_length_weeks.py`
- `scripts/did_33_cancel_vs_reinstated_ztest.py`
- `scripts/did_34_topic_prepost_portfolio.py`
- `scripts/did_35_heterogeneity_extension.py`
- `scripts/did_37_build_no_preprint_panel.py`

These support the canonical pipeline:

- `scripts/did_01_build_investigator_anchor_table.py`
- `scripts/did_02_fetch_publications_for_matched_researchers.py`
- `scripts/did_02b_enrich_publication_abstracts.py`
- `scripts/did_02c_enrich_publication_categories.py`
- `scripts/did_02d_merge_publication_flags.py`
- `scripts/did_02e_audit_enriched_master.py`
- `scripts/did_03_build_panel.py`
- `scripts/did_03b_filter_schemeA_nooverlap.py`
- `scripts/did_09_build_pi_characteristics.py`

### Legacy but Useful

Keep these because they document earlier analyses and robustness:

- `scripts/did_12_freeze_cancel_analysis.py`
- `scripts/did_13_prestige_heterogeneity.py`
- `scripts/did_14_topic_direction_mvp.py`
- `scripts/did_16_topic_bridge_demand.py`
- `scripts/did_20_topic_pivot_mechanism.py`
- `scripts/did_21_topic_pivot_robustness.py`
- `scripts/did_24_topic_funding_channel_proxy.py`
- `scripts/did_26_all_directions_topic_demand.py`
- `scripts/did_29_topic_funding_channel_strictish.py`

### Exploratory or Presentation-Focused

These are useful but should not be the first files someone reads:

- `scripts/did_05*.py`
- `scripts/did_06*.py`
- `scripts/make_lab_presentation.py`
- `scripts/style_lab_presentation.py`

### Control-Building Variants

Keep until the matching pipeline is fully frozen:

- `scripts/build_control_top2_sameyear.py`
- `scripts/build_control_oldlogic_with_enriched_treated.py`
- `scripts/build_control_oldstyle_outputs.py`
- `scripts/rebuild_control_oldlogic_from_official_treated.py`

---

## 7. Reproducible Run Order

The full pipeline can be thought of as two levels: base-data rebuild and current advisor-updated rerun.

### Level A: Base-Data Rebuild

Only rerun this if raw data or matching needs to be rebuilt.

1. Build or refresh treated PI names:
   - `python scripts/enrich_treated_pi_names_from_official.py`
   - `python scripts/rebuild_true_pi_level_with_copis.py`

2. Build controls:
   - `python scripts/rebuild_control_oldlogic_from_official_treated.py`
   - `build_control_top2_sameyear.py` is retained as an alternative topic/year
     matching design, not the canonical builder.

3. Build anchor table:
   - `python scripts/did_01_build_investigator_anchor_table.py`

4. Fetch and enrich publication data:
   - `python scripts/did_02_fetch_publications_for_matched_researchers.py`
   - `python scripts/did_02b_enrich_publication_abstracts.py`
   - `python scripts/did_02c_enrich_publication_categories.py`
   - `python scripts/did_02d_merge_publication_flags.py`
   - `python scripts/did_02e_audit_enriched_master.py`

5. Build panel:
   - `python scripts/did_03_build_panel.py`
   - `python scripts/did_03b_filter_schemeA_nooverlap.py`

6. Build PI characteristics:
   - `python scripts/did_09_build_pi_characteristics.py`

Expected base outputs:

- `output/did_investigator_anchor_table.csv`
- `output/did_publications_enriched_master.csv`
- `output/did_panel_long_schemeA_keepTreatedCleanPair.csv`
- `output/did_pi_characteristics.csv`

### Level B: Current Advisor-Updated Rerun

Run this when base outputs already exist.

1. Group proportions:
   - `python scripts/did_30_group_proportions.py`

2. Main effects and pooled Wald:
   - `python scripts/did_31_main_effects_cancel_vs_reinstated.py`

3. Reinstated-only freeze-length dosage in weeks:
   - `python scripts/did_32_reinstated_freeze_length_weeks.py`

4. Separate-estimate z-test:
   - `python scripts/did_33_cancel_vs_reinstated_ztest.py`

5. Simplified topic pre/post portfolio:
   - `python scripts/did_34_topic_prepost_portfolio.py`

6. Heterogeneity extension:
   - `python scripts/did_35_heterogeneity_extension.py`

Expected current outputs:

- `output/did_30_group_proportions.csv`
- `output/did_31_main_effects_table.csv`
- `output/did_32_reinstated_freeze_length_weeks_table.csv`
- `output/did_33_cancel_vs_reinstated_ztest.json`
- `output/did_34_topic_prepost_effects.csv`
- `output/did_35_heterogeneity_extension_table.csv`

---

## 8. Inputs Required for the Current Pipeline

The current `did_30` to `did_35` scripts require:

- `output/did_panel_long_schemeA_keepTreatedCleanPair.csv`
- `output/did_investigator_anchor_table.csv`
- `output/treated_grant_cancel_type_classification_strict.csv`
- `output/treated_official_pi_enriched_combined.csv`
- `output/did_publications_enriched_master.csv`
- `output/did_pi_characteristics.csv`

If these files exist, the advisor-updated analysis can be rerun without rebuilding all earlier raw-data steps.

---

## 9. Open Items Before Final Code Packaging

Before moving or uploading the full code package:

1. Decide whether old `freeze-only` language should be renamed in legacy
   outputs or only in current outputs.
2. Decide whether `did_34` should also be run for `Reinstated` pairs, not just
   `Cancelled` pairs.
3. Add race/gender heterogeneity only if reliable fields are added to
   `did_pi_characteristics.csv`.
4. Confirm redistribution rights before sharing provider-derived or
   researcher-level data.

---

## 10. Practical Reading Order for a New Collaborator

If someone new joins the project, give them this order:

1. `README.md`
2. `PROJECT_CODE_ORGANIZATION.md`
3. `output/did_36_full_logic_and_computation_walkthrough_cn.md`
4. `output/mid_july_result_memo.md`
5. `output/did_intensity_report.md`
6. `output/topic_remaining_tasks_completion_memo.md`
7. Current scripts `did_30` to `did_35`

This avoids making them read all exploratory scripts before they understand the current empirical story.
