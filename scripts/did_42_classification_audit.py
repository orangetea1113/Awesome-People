"""Audit v3 group classification and sensitivity to ambiguous mappings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_common import assign_july_group, manual_wald_equality_test, read_observable_panel
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"

TABLE_OUT = OUTPUT_DIR / "did_42_classification_audit_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_42_classification_audit_summary.json"
TARGET_GROUPS = ("Cancelled", "Reinstated")
REQUIRED_PANEL_COLS = ["pub_count", "k", "treated", "calendar_year_mid", "investigator_key", "pair_id"]
DEFINITION_VERSION = "v3_refined_ambiguous_subset_2026-07-25"


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    parser.add_argument("--strict", type=Path, default=STRICT_CSV)
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def _build_pair_map(anchor: pd.DataFrame, strict: pd.DataFrame, scenario: str) -> pd.DataFrame:
    treated = anchor[anchor["side"].astype(str).str.lower().eq("treated")].copy()
    treated["treated_grant_key"] = treated["treated_grant_key"].astype(str).str.strip()
    x = strict[["grant_id_harmonized", "cancel_type_strict", "detailed_status", "group_v3"]].drop_duplicates(
        "grant_id_harmonized"
    )
    pair = (
        treated[["pair_id", "treated_grant_key"]]
        .dropna()
        .drop_duplicates("pair_id")
        .merge(x, left_on="treated_grant_key", right_on="grant_id_harmonized", how="left")
    )
    if scenario == "exclude_ambiguous":
        pair.loc[pair["cancel_type_strict"].astype(str).str.lower().eq("ambiguous_or_other"), "group_v3"] = "Other/Unknown"
    pair["group_v3"] = pair["group_v3"].fillna("Other/Unknown")
    return pair


def _run_main_like(feols: object, panel: pd.DataFrame, pair_map: pd.DataFrame, fe_unit: str) -> dict[str, object]:
    d = panel.merge(pair_map[["pair_id", "group_v3"]], on="pair_id", how="left")
    d["group_v3"] = d["group_v3"].fillna("Other/Unknown")
    d = d[d["group_v3"].isin(TARGET_GROUPS)].copy()
    d["cancel_post"] = d["treated"] * d["post"] * d["group_v3"].eq(TARGET_GROUPS[0]).astype(int)
    d["reinstated_post"] = d["treated"] * d["post"] * d["group_v3"].eq(TARGET_GROUPS[1]).astype(int)
    fe_block = "pair_id + calendar_year_mid" if fe_unit == "pair" else "investigator_key + calendar_year_mid"
    r = feols(
        f"pub_count ~ cancel_post + reinstated_post | {fe_block}",
        data=d,
        vcov={"CRV1": "pair_id"},
    )
    return {
        "fe_unit": fe_unit,
        "n_obs": int(r._N),
        "n_pairs": int(d["pair_id"].nunique()),
        "pairs_cancelled": int(d.loc[d["group_v3"] == TARGET_GROUPS[0], "pair_id"].nunique()),
        "pairs_reinstated": int(d.loc[d["group_v3"] == TARGET_GROUPS[1], "pair_id"].nunique()),
        "cancel_post": {
            "beta": float(r.coef().get("cancel_post")),
            "se": float(r.se().get("cancel_post")),
            "pval": float(r.pvalue().get("cancel_post")),
        },
        "reinstated_post": {
            "beta": float(r.coef().get("reinstated_post")),
            "se": float(r.se().get("reinstated_post")),
            "pval": float(r.pvalue().get("reinstated_post")),
        },
        "wald_cancel_vs_reinstated": manual_wald_equality_test(r, "cancel_post", "reinstated_post"),
    }


def main() -> int:
    """Create classification diagnostics and scenario sensitivity checks."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_42] pyfixest not installed: {exc}")
        return 2

    strict = pd.read_csv(args.strict, dtype=str, keep_default_na=False, na_values=[""])
    strict["grant_id_harmonized"] = strict["grant_id_harmonized"].astype(str).str.strip()
    strict["cancel_type_strict"] = strict["cancel_type_strict"].astype(str).str.strip()
    strict["detailed_status"] = strict["detailed_status"].astype(str).str.strip()
    strict["group_v3"] = strict.apply(
        lambda row: assign_july_group(row.get("cancel_type_strict", ""), row.get("detailed_status", "")),
        axis=1,
    )

    anchor = pd.read_csv(args.anchor, dtype=str, keep_default_na=False, na_values=[""])
    panel = read_observable_panel(args.panel, ["pub_count", "k", "treated", "observable_flag", "calendar_year_mid"])
    missing = [c for c in REQUIRED_PANEL_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"missing required panel columns: {missing}")
    panel = panel.dropna(subset=REQUIRED_PANEL_COLS).copy()
    panel["pub_count"] = panel["pub_count"].astype(float)
    panel["k"] = panel["k"].astype(int)
    panel["treated"] = panel["treated"].astype(int)
    panel["post"] = (panel["k"] >= 0).astype(int)
    panel["pair_id"] = panel["pair_id"].astype(str).str.strip()

    pair_default = _build_pair_map(anchor, strict, "v3_default")
    pair_excl_amb = _build_pair_map(anchor, strict, "exclude_ambiguous")

    raw_tab = (
        strict.groupby(["cancel_type_strict", "detailed_status", "group_v3"], dropna=False)
        .size()
        .reset_index(name="n_grants")
        .sort_values("n_grants", ascending=False)
    )

    pair_tab_default = (
        pair_default.groupby(["cancel_type_strict", "detailed_status", "group_v3"], dropna=False)
        .size()
        .reset_index(name="n_pairs")
        .sort_values("n_pairs", ascending=False)
    )
    pair_tab_default["table_type"] = "matched_pairs_v3_default"
    raw_tab["table_type"] = "raw_grants_v3_default"
    audit_table = pd.concat([raw_tab, pair_tab_default], axis=0, ignore_index=True)
    audit_table.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    sensitivity = {
        "v3_default": {
            "pair_fe": _run_main_like(feols, panel, pair_default, "pair"),
            "investigator_fe": _run_main_like(feols, panel, pair_default, "investigator"),
        },
        "exclude_ambiguous_from_reinstated": {
            "pair_fe": _run_main_like(feols, panel, pair_excl_amb, "pair"),
            "investigator_fe": _run_main_like(feols, panel, pair_excl_amb, "investigator"),
        },
    }

    ambiguous_mask = strict["cancel_type_strict"].str.lower().eq("ambiguous_or_other")
    summary = {
        "definition_version": DEFINITION_VERSION,
        "raw_counts": {
            "n_grants_total": int(len(strict)),
            "n_ambiguous_or_other": int(ambiguous_mask.sum()),
            "n_ambiguous_frozen": int((ambiguous_mask & strict["detailed_status"].str.lower().eq("frozen")).sum()),
            "n_ambiguous_not_frozen": int((ambiguous_mask & ~strict["detailed_status"].str.lower().eq("frozen")).sum()),
        },
        "matched_pair_counts_v3_default": {
            "n_pairs_total": int(pair_default["pair_id"].nunique()),
            "n_pairs_cancelled": int(
                pair_default.loc[pair_default["group_v3"] == TARGET_GROUPS[0], "pair_id"].nunique()
            ),
            "n_pairs_reinstated": int(
                pair_default.loc[pair_default["group_v3"] == TARGET_GROUPS[1], "pair_id"].nunique()
            ),
            "n_pairs_still_frozen": int(
                pair_default.loc[pair_default["group_v3"] == "Still Frozen", "pair_id"].nunique()
            ),
        },
        "sensitivity_main_effects": sensitivity,
        "table_out": str(args.table_out),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_42] wrote {args.table_out}")
    print(f"[did_42] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
