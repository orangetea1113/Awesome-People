# Advisor Sharing Manifest

This manifest separates reproducible code from data that may need to be shared
through a restricted drive rather than GitHub.

## Commit to GitHub

- `README.md`, `PROJECT_CODE_ORGANIZATION.md`, and this manifest
- `requirements.txt` and `.gitignore`
- `scripts/project_paths.py`, `scripts/did_common.py`
- `scripts/dimensions_common.py`, `scripts/dimensions_env.py`
- `scripts/enrich_official_fields.py` and `scripts/grant_pipeline/`
- Canonical data-build scripts:
  - `enrich_treated_pi_names_from_official.py`
  - `rebuild_true_pi_level_with_copis.py`
  - `rebuild_control_oldlogic_from_official_treated.py`
  - `did_01_build_investigator_anchor_table.py`
  - `did_02_fetch_publications_for_matched_researchers.py`
  - `did_02b_enrich_publication_abstracts.py`
  - `did_02c_enrich_publication_categories.py`
  - `did_02d_merge_publication_flags.py`
  - `did_02e_audit_enriched_master.py`
  - `did_03_build_panel.py`
  - `did_03b_filter_schemeA_nooverlap.py`
  - `did_09_build_pi_characteristics.py`
- Current advisor-facing analyses: `did_30` through `did_35`, plus `did_37`
- Robustness/diagnostic analyses added for seal-readiness:
  - `did_38_event_study_main_effects.py`
  - `did_39_reinstated_path_robustness.py`
  - `did_40_main_effects_ppml.py`
  - `did_42_classification_audit.py`
- `build_control_top2_sameyear.py` only as a clearly labelled alternative

## Minimum analysis bundle

Advisors can rerun `did_30` through `did_35` without calling external APIs if
these files are supplied in `output/`:

- `did_panel_long_schemeA_keepTreatedCleanPair.csv`
- `did_investigator_anchor_table.csv`
- `treated_grant_cancel_type_classification_strict.csv`
- `treated_official_pi_enriched_combined.csv`
- `did_publications_enriched_master.csv`
- `did_pi_characteristics.csv`

These files may contain provider-derived or researcher-level data. Confirm
redistribution rights and use a restricted institutional drive when required.
They are ignored by Git by default.

## Inputs needed for a full rebuild

The full rebuild additionally needs the raw grant-event files used by the
treated roster, matching, classification, and PI-characteristics scripts.
Exact paths can be overridden with each script's command-line options. Because
these sources can be large, private, or licensed, do not upload them blindly.

The repository defaults currently expect these frozen source files in `input/`:

- `combined_harmonized_events.csv`
- `nih_v3_terminations.csv`
- `nsf_terminations.csv`
- `treated_grants_harmonized.csv`
- `nih_control_candidates_clean.csv`
- `nsf_control_candidates_clean.csv`

External services used by the rebuild:

- Dimensions API for publication records
- NIH RePORTER API for NIH project and PI fields
- NSF Award Search API for NSF project and PI fields

Store Dimensions credentials in environment variables or a local
`.env.dimensions` file. Never commit that file.

## Small result files suitable for advisor review

After checking for disclosure restrictions, the following generated artifacts
are usually small enough to share:

- `did_30_group_proportions.csv` and its summary JSON
- `did_31_main_effects_table.csv` and its summary JSON
- `did_32_reinstated_freeze_length_weeks_table.csv` and its summary JSON
- `did_33_cancel_vs_reinstated_ztest.json`
- `did_34_topic_prepost_effects.csv` and its summary JSON
- `did_35_heterogeneity_extension_table.csv` and its summary JSON
- `did_37_preprint_stats.json`
- `did_38_event_study_table.csv` and its summary JSON
- `did_39_reinstated_path_robustness_table.csv` and its summary JSON
- `did_40_main_effects_ppml_table.csv` and its summary JSON
- `did_42_classification_audit_table.csv` and its summary JSON

The publication-level master, researcher-year panels, API caches, checkpoints,
backups, and credentials should remain outside the public repository.
