"""Estimate publication effects for cancelled and reinstated grants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_common import (
    format_regression_result,
    manual_wald_equality_test,
    read_observable_panel,
    read_pair_groups,
)
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"

TABLE_OUT = OUTPUT_DIR / "did_31_main_effects_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_31_main_effects_summary.json"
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
        help="Fixed-effect unit for main and subgroup DiD models.",
    )
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def main() -> int:
    """Run pooled and group-specific DiD regressions."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_31] pyfixest not installed: {exc}")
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

    d = panel.merge(pair_group[["pair_id", "group"]], on="pair_id", how="left")
    d["group"] = d["group"].fillna("Other/Unknown")

    keep_pairs = set(d.loc[d["group"].isin(TARGET_GROUPS), "pair_id"].astype(str).unique().tolist())
    dm = d[d["pair_id"].isin(keep_pairs)].copy()

    dm["cancel_post"] = dm["treated"] * dm["post"] * dm["group"].eq("Cancelled").astype(int)
    dm["reinstated_post"] = dm["treated"] * dm["post"] * dm["group"].eq("Reinstated").astype(int)
    dm["treat_post"] = dm["treated"] * dm["post"]

    rows: list[dict] = []
    summary: dict[str, object] = {}
    fe_block = "pair_id + calendar_year_mid" if args.fe_unit == "pair" else "investigator_key + calendar_year_mid"

    r_pool = feols(
        f"pub_count ~ cancel_post + reinstated_post | {fe_block}",
        data=dm,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(
        format_regression_result(
            r_pool,
            {"model": "pooled_cancel_vs_reinstated"},
            "cancel_post",
        )
    )
    rows.append(
        format_regression_result(
            r_pool,
            {"model": "pooled_cancel_vs_reinstated"},
            "reinstated_post",
        )
    )
    summary["wald_cancel_vs_reinstated"] = manual_wald_equality_test(
        r_pool,
        "cancel_post",
        "reinstated_post",
    )

    d_cancel = dm[dm["group"] == TARGET_GROUPS[0]].copy()
    d_rein = dm[dm["group"] == TARGET_GROUPS[1]].copy()
    r_cancel = feols(
        f"pub_count ~ treat_post | {fe_block}",
        data=d_cancel,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(
        format_regression_result(r_cancel, {"model": "cancelled_only_sample"}, "treat_post")
    )

    r_rein = feols(
        f"pub_count ~ treat_post | {fe_block}",
        data=d_rein,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(
        format_regression_result(r_rein, {"model": "reinstated_only_sample"}, "treat_post")
    )

    table = pd.DataFrame(rows)
    table.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    summary.update(
        {
            "fe_unit": args.fe_unit,
            "sample_counts": {
                "pairs_total_observable": int(panel["pair_id"].nunique()),
                "pairs_cancelled": int(d_cancel["pair_id"].nunique()),
                "pairs_reinstated": int(d_rein["pair_id"].nunique()),
                "pairs_still_frozen": int(d.loc[d["group"] == "Still Frozen", "pair_id"].nunique()),
                "pairs_used_main_spec": int(dm["pair_id"].nunique()),
            },
            "table_out": str(args.table_out),
        }
    )

    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_31] wrote {args.table_out}")
    print(f"[did_31] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
