"""Split reinstated grants by restoration path and re-estimate main effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_common import format_regression_result, manual_wald_equality_test, read_observable_panel
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"

TABLE_OUT = OUTPUT_DIR / "did_39_reinstated_path_robustness_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_39_reinstated_path_robustness_summary.json"
PATH_GROUPS = ("Cancelled", "Reinstated_CancelThenReinstated", "Reinstated_FreezeOnlyUnfrozen")
REQUIRED_PANEL_COLS = ["pub_count", "k", "treated", "calendar_year_mid", "investigator_key", "pair_id"]
AMBIGUOUS_TO_REINSTATED_STATUSES = {
    "unfrozen (confirmed)",
    "renewed after delay",
    "unfrozen",
}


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
        help="Fixed-effect unit for path-specific DiD models.",
    )
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def _map_path(cancel_type: str, detailed_status: str) -> str:
    cancel_type = str(cancel_type or "").strip().lower()
    detailed_status = str(detailed_status or "").strip().lower()
    if cancel_type == "cancelled_permanent_strict":
        return "Cancelled"
    if cancel_type == "cancelled_reinstated_strict":
        return "Reinstated_CancelThenReinstated"
    if (
        cancel_type == "ambiguous_or_other"
        and detailed_status in AMBIGUOUS_TO_REINSTATED_STATUSES
    ):
        return "Reinstated_FreezeOnlyUnfrozen"
    if detailed_status == "frozen":
        return "Still Frozen"
    return "Other/Unknown"


def main() -> int:
    """Estimate pooled and subgroup effects by reinstatement path."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_39] pyfixest not installed: {exc}")
        return 2

    strict = pd.read_csv(args.strict, dtype=str, keep_default_na=False, na_values=[""])
    strict["grant_id_harmonized"] = strict["grant_id_harmonized"].astype(str).str.strip()
    strict["path_group"] = strict.apply(
        lambda row: _map_path(row.get("cancel_type_strict", ""), row.get("detailed_status", "")),
        axis=1,
    )

    anchor = pd.read_csv(args.anchor, dtype=str, keep_default_na=False, na_values=[""])
    treated = anchor[anchor["side"].astype(str).str.lower().eq("treated")].copy()
    treated["treated_grant_key"] = treated["treated_grant_key"].astype(str).str.strip()
    pair_group = (
        treated[["pair_id", "treated_grant_key"]]
        .dropna()
        .drop_duplicates("pair_id")
        .merge(
            strict[["grant_id_harmonized", "path_group", "cancel_type_strict"]].drop_duplicates("grant_id_harmonized"),
            left_on="treated_grant_key",
            right_on="grant_id_harmonized",
            how="left",
        )
    )
    pair_group["path_group"] = pair_group["path_group"].fillna("Other/Unknown")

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

    d = panel.merge(pair_group[["pair_id", "path_group"]], on="pair_id", how="left")
    d["path_group"] = d["path_group"].fillna("Other/Unknown")
    d = d[d["path_group"].isin(PATH_GROUPS)].copy()

    d["cancel_post"] = d["treated"] * d["post"] * d["path_group"].eq(PATH_GROUPS[0]).astype(int)
    d["rein_cancel_post"] = (
        d["treated"] * d["post"] * d["path_group"].eq(PATH_GROUPS[1]).astype(int)
    )
    d["rein_freeze_post"] = (
        d["treated"] * d["post"] * d["path_group"].eq(PATH_GROUPS[2]).astype(int)
    )
    d["treat_post"] = d["treated"] * d["post"]

    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {}
    fe_block = "pair_id + calendar_year_mid" if args.fe_unit == "pair" else "investigator_key + calendar_year_mid"

    r_pool = feols(
        f"pub_count ~ cancel_post + rein_cancel_post + rein_freeze_post | {fe_block}",
        data=d,
        vcov={"CRV1": "pair_id"},
    )
    rows.append(format_regression_result(r_pool, {"model": "pooled_path_split"}, "cancel_post"))
    rows.append(format_regression_result(r_pool, {"model": "pooled_path_split"}, "rein_cancel_post"))
    rows.append(format_regression_result(r_pool, {"model": "pooled_path_split"}, "rein_freeze_post"))

    summary["wald_path_comparisons"] = {
        "cancel_vs_rein_cancel_path": manual_wald_equality_test(r_pool, "cancel_post", "rein_cancel_post"),
        "cancel_vs_rein_freeze_path": manual_wald_equality_test(r_pool, "cancel_post", "rein_freeze_post"),
        "rein_cancel_path_vs_rein_freeze_path": manual_wald_equality_test(
            r_pool, "rein_cancel_post", "rein_freeze_post"
        ),
    }

    subgroup_specs = [
        ("cancelled_only_sample", PATH_GROUPS[0]),
        ("reinstated_cancel_then_reinstated_only", PATH_GROUPS[1]),
        ("reinstated_freeze_only_unfrozen_only", PATH_GROUPS[2]),
    ]
    for model_name, group_name in subgroup_specs:
        ds = d[d["path_group"] == group_name].copy()
        r = feols(f"pub_count ~ treat_post | {fe_block}", data=ds, vcov={"CRV1": "pair_id"})
        rows.append(format_regression_result(r, {"model": model_name}, "treat_post"))

    table = pd.DataFrame(rows)
    table.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    summary.update(
        {
            "fe_unit": args.fe_unit,
            "sample_counts": {
                "pairs_total_observable": int(panel["pair_id"].nunique()),
                "pairs_cancelled": int(d.loc[d["path_group"] == PATH_GROUPS[0], "pair_id"].nunique()),
                "pairs_rein_cancel_then_reinstated": int(
                    d.loc[d["path_group"] == PATH_GROUPS[1], "pair_id"].nunique()
                ),
                "pairs_rein_freeze_only_unfrozen": int(
                    d.loc[d["path_group"] == PATH_GROUPS[2], "pair_id"].nunique()
                ),
                "pairs_used_spec": int(d["pair_id"].nunique()),
            },
            "table_out": str(args.table_out),
        }
    )
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_39] wrote {args.table_out}")
    print(f"[did_39] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
