"""Run PPML robustness for cancelled versus reinstated main effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_common import format_regression_result, manual_wald_equality_test, read_observable_panel, read_pair_groups
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"

TABLE_OUT = OUTPUT_DIR / "did_40_main_effects_ppml_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_40_main_effects_ppml_summary.json"
TARGET_GROUPS = ("Cancelled", "Reinstated")
REQUIRED_PANEL_COLS = ["pub_count", "k", "treated", "calendar_year_mid", "investigator_key", "pair_id"]


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    parser.add_argument("--strict", type=Path, default=STRICT_CSV)
    parser.add_argument(
        "--fe-unit",
        choices=["pair", "investigator"],
        default="pair",
        help="Fixed-effect unit for PPML models.",
    )
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def main() -> int:
    """Estimate pooled and subgroup PPML regressions."""
    args = parse_args()
    try:
        from pyfixest.estimation import fepois
    except Exception as exc:
        print(f"[did_40] pyfixest fepois not installed: {exc}")
        return 2

    pair_group = read_pair_groups(args.anchor, args.strict)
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
    panel = panel[panel["pub_count"] >= 0].copy()

    d = panel.merge(pair_group[["pair_id", "group"]], on="pair_id", how="left")
    d["group"] = d["group"].fillna("Other/Unknown")
    d = d[d["group"].isin(TARGET_GROUPS)].copy()

    d["cancel_post"] = d["treated"] * d["post"] * d["group"].eq(TARGET_GROUPS[0]).astype(int)
    d["reinstated_post"] = d["treated"] * d["post"] * d["group"].eq(TARGET_GROUPS[1]).astype(int)
    d["treat_post"] = d["treated"] * d["post"]

    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    fe_block = "pair_id + calendar_year_mid" if args.fe_unit == "pair" else "investigator_key + calendar_year_mid"

    r_pool = fepois(
        f"pub_count ~ cancel_post + reinstated_post | {fe_block}",
        data=d,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(format_regression_result(r_pool, {"model": "ppml_pooled_cancel_vs_reinstated"}, "cancel_post"))
    rows.append(format_regression_result(r_pool, {"model": "ppml_pooled_cancel_vs_reinstated"}, "reinstated_post"))
    summary["wald_cancel_vs_reinstated"] = manual_wald_equality_test(r_pool, "cancel_post", "reinstated_post")

    d_cancel = d[d["group"] == TARGET_GROUPS[0]].copy()
    d_rein = d[d["group"] == TARGET_GROUPS[1]].copy()

    r_cancel = fepois(
        f"pub_count ~ treat_post | {fe_block}",
        data=d_cancel,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(format_regression_result(r_cancel, {"model": "ppml_cancelled_only_sample"}, "treat_post"))

    r_rein = fepois(
        f"pub_count ~ treat_post | {fe_block}",
        data=d_rein,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(format_regression_result(r_rein, {"model": "ppml_reinstated_only_sample"}, "treat_post"))

    pd.DataFrame(rows).to_csv(args.table_out, index=False, encoding="utf-8-sig")
    summary.update(
        {
            "fe_unit": args.fe_unit,
            "sample_counts": {
                "pairs_cancelled": int(d_cancel["pair_id"].nunique()),
                "pairs_reinstated": int(d_rein["pair_id"].nunique()),
                "pairs_used_main_spec": int(d["pair_id"].nunique()),
                "n_obs": int(len(d)),
            },
            "table_out": str(args.table_out),
        }
    )
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_40] wrote {args.table_out}")
    print(f"[did_40] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
