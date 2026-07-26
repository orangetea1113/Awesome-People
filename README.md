# CancelGrant Dimensions Analysis

This repository studies how grant cancellation and temporary funding freezes
affect publication output and research direction. It builds matched
treated-control researcher panels from grant records and Dimensions
publications, then estimates fixed-effect difference-in-differences models.

## Current definitions (v3 refined, frozen on 2026-07-25)

- `Cancelled`: only grants with `cancel_type_strict == cancelled_permanent_strict`
  (permanently cancelled, not restored).
- `Reinstated`: all grants that ultimately recovered funding:
  - `cancel_type_strict == cancelled_reinstated_strict`, or
  - `cancel_type_strict == ambiguous_or_other` with `detailed_status` in
    `{Unfrozen (confirmed), Renewed after delay, Unfrozen}`.
- `Still Frozen`: `detailed_status == frozen`; excluded from the main regressions.

The definitions are centralized in `scripts/did_common.py`. Version metadata is
tracked in `DEFINITION_VERSION.md`. If any memo or walkthrough conflicts with
this section, treat `README.md`, `DEFINITION_VERSION.md`, and `did_common.py`
as authoritative.

## Current claim boundary (required for advisor/report use)

- Robust: permanent cancellation is associated with lower publication counts.
- Not yet robust: the reinstated effect is specification-sensitive across FE and
  estimator families.
- Identification caveat: event-time support is limited (`k=-3,-2,-1,0`), and
  the pair-FE cancelled pre-trend joint test rejects strict neutrality.

## Setup

Use Python 3.8 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dimensions credentials belong in environment variables or an untracked
`.env.dimensions` file. Never commit credentials.

## Reproduce the advisor-facing analyses

Place the six files in the "Minimum analysis bundle" section of
`SHARE_MANIFEST.md` under `output/`, then run:

```powershell
python scripts/did_30_group_proportions.py
python scripts/did_31_main_effects_cancel_vs_reinstated.py
python scripts/did_32_reinstated_freeze_length_weeks.py
python scripts/did_33_cancel_vs_reinstated_ztest.py
python scripts/did_34_topic_prepost_portfolio.py
python scripts/did_35_heterogeneity_extension.py
```

`did_31` is the primary comparison: one pooled fixed-effect model estimates
both treatment effects and tests their equality with a Wald test.
`did_33` is the supplementary comparison based on separately estimated models.

Use `python <script> --help` to override default input or output paths.

## Full rebuild

The full pipeline adds three earlier stages:

1. Build the treated PI roster and matched controls.
2. Fetch and enrich publication records.
3. Build the investigator anchor table, annual panel, and PI characteristics.

The exact run order and the distinction between canonical and exploratory
scripts are documented in `PROJECT_CODE_ORGANIZATION.md`.
`SHARE_MANIFEST.md` explains which code and data should be shared through
GitHub versus a restricted drive.
