"""Estimate freeze-length dosage effects among reinstated pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from did_common import format_regression_result, read_observable_panel, read_pair_groups
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"
ENRICHED_CSV = OUTPUT_DIR / "treated_official_pi_enriched_combined.csv"

TABLE_OUT = OUTPUT_DIR / "did_32_reinstated_freeze_length_weeks_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_32_reinstated_freeze_length_weeks_summary.json"
REQUIRED_PANEL_COLS = ["pub_count", "k", "treated", "calendar_year_mid", "investigator_key", "pair_id"]


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    parser.add_argument("--strict", type=Path, default=STRICT_CSV)
    parser.add_argument("--enriched", type=Path, default=ENRICHED_CSV)
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def main() -> int:
    """Run reinstated-pair dosage regressions in weeks."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_32] pyfixest not installed: {exc}")
        return 2

    enriched = pd.read_csv(args.enriched, dtype=str, keep_default_na=False, na_values=[""])
    enriched["grant_id"] = enriched["grant_id"].astype(str).str.strip()
    for c in ["frozen_date", "unfrozen_date"]:
        if c not in enriched.columns:
            enriched[c] = ""
    meta = enriched[["grant_id", "frozen_date", "unfrozen_date"]].drop_duplicates("grant_id")

    pair = read_pair_groups(args.anchor, args.strict)
    pair = pair.merge(meta, left_on="treated_grant_key", right_on="grant_id", how="left")

    fr = pd.to_datetime(pair["frozen_date"], errors="coerce")
    un = pd.to_datetime(pair["unfrozen_date"], errors="coerce")
    dur_days = (un - fr).dt.days
    dur_days = dur_days.where(fr.notna(), np.nan).where(dur_days >= 0, np.nan)
    pair["freeze_length_days"] = dur_days
    pair["freeze_length_weeks"] = pair["freeze_length_days"] / 7.0

    panel = read_observable_panel(
        args.panel,
        ["pub_count", "k", "treated", "observable_flag", "calendar_year_mid"],
    )
    missing = [c for c in REQUIRED_PANEL_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"missing required panel columns: {missing}")
    panel = panel.dropna(subset=REQUIRED_PANEL_COLS).copy()
    panel["pub_count"] = panel["pub_count"].astype(float)
    panel["k"] = panel["k"].astype(int)
    panel["treated"] = panel["treated"].astype(int)
    panel["post"] = (panel["k"] >= 0).astype(int)
    panel["pair_id"] = panel["pair_id"].astype(str).str.strip()
    panel["treat_post"] = panel["treated"] * panel["post"]

    analysis_pairs = set(panel["pair_id"].astype(str).unique().tolist())
    pair = pair[pair["pair_id"].astype(str).isin(analysis_pairs)].copy()

    d = panel.merge(pair[["pair_id", "group", "freeze_length_weeks"]], on="pair_id", how="left")
    d_rein = d[d["group"] == "Reinstated"].copy()
    d_rein["dose"] = np.where(d_rein["treated"] == 1, d_rein["freeze_length_weeks"], 0.0)
    d_rein = d_rein[~((d_rein["treated"] == 1) & (d_rein["freeze_length_weeks"].isna()))].copy()
    d_rein["dose_post"] = d_rein["dose"] * d_rein["post"]

    rows: list[dict] = []
    r_dose = feols(
        "pub_count ~ dose_post | investigator_key + calendar_year_mid",
        data=d_rein,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(
        format_regression_result(r_dose, {"model": "reinstated_dose_only"}, "dose_post")
    )

    r_with_level = feols(
        "pub_count ~ treat_post + dose_post | investigator_key + calendar_year_mid",
        data=d_rein,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(
        format_regression_result(
            r_with_level,
            {"model": "reinstated_treat_plus_dose"},
            "treat_post",
        )
    )
    rows.append(
        format_regression_result(
            r_with_level,
            {"model": "reinstated_treat_plus_dose"},
            "dose_post",
        )
    )

    pd.DataFrame(rows).to_csv(args.table_out, index=False, encoding="utf-8-sig")

    summary = {
        "freeze_length_unit": "weeks",
        "sample_counts": {
            "pairs_reinstated_total": int(pair.loc[pair["group"] == "Reinstated", "pair_id"].nunique()),
            "pairs_reinstated_with_nonnull_weeks": int(
                pair.loc[(pair["group"] == "Reinstated") & pair["freeze_length_weeks"].notna(), "pair_id"].nunique()
            ),
            "n_obs_model": int(len(d_rein)),
        },
        "freeze_length_weeks_stats_treated": {
            "mean": float(
                d_rein.loc[d_rein["treated"] == 1, "freeze_length_weeks"].dropna().mean()
            ),
            "median": float(
                d_rein.loc[d_rein["treated"] == 1, "freeze_length_weeks"].dropna().median()
            ),
            "p75": float(
                d_rein.loc[d_rein["treated"] == 1, "freeze_length_weeks"].dropna().quantile(0.75)
            ),
        },
        "table_out": str(args.table_out),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_32] wrote {args.table_out}")
    print(f"[did_32] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
