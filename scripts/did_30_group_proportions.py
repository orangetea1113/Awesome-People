"""Report July cancellation-group proportions for grants and matched pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_common import read_group_classification, read_pair_groups
from project_paths import OUTPUT_DIR

STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"

TABLE_OUT = OUTPUT_DIR / "did_30_group_proportions.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_30_group_proportions_summary.json"

SUMMARY_MAPPING_NOTES = {
    "cancelled": "cancel_type_strict == cancelled_permanent_strict",
    "reinstated": (
        "cancel_type_strict == cancelled_reinstated_strict OR "
        "(cancel_type_strict == ambiguous_or_other and detailed_status in "
        "[Unfrozen (confirmed), Renewed after delay, Unfrozen])"
    ),
    "still_frozen": "detailed_status == frozen",
    "other_unknown": "anything not captured by the three groups above",
}
MATCHED_SOURCE_NOTE = "observable_flag == 1 in did_panel_long_schemeA_keepTreatedCleanPair.csv"


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", type=Path, default=STRICT_CSV)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def make_share_table(df: pd.DataFrame, universe_name: str, id_col: str) -> pd.DataFrame:
    """Count unique members and calculate group shares."""
    missing = [c for c in [id_col, "group"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns for share table: {missing}")
    base = df[[id_col, "group"]].drop_duplicates(id_col).copy()
    total = int(base[id_col].nunique())
    g = (
        base.groupby("group", as_index=False)[id_col]
        .nunique()
        .rename(columns={id_col: "count"})
        .sort_values("count", ascending=False)
    )
    g["share"] = g["count"] / total if total else 0.0
    g["universe"] = universe_name
    g["total_in_universe"] = total
    return g[["universe", "group", "count", "share", "total_in_universe"]]


def read_observable_pairs(panel_path: Path) -> set[str]:
    """Return pair IDs with observable_flag == 1."""
    panel = pd.read_csv(panel_path, dtype=str, keep_default_na=False, na_values=[""])
    missing = [c for c in ["observable_flag", "pair_id"] if c not in panel.columns]
    if missing:
        raise ValueError(f"missing required panel columns: {missing}")
    panel["observable_flag"] = pd.to_numeric(panel["observable_flag"], errors="coerce")
    return set(
        panel.loc[panel["observable_flag"] == 1, "pair_id"]
        .astype(str)
        .str.strip()
        .tolist()
    )


def main() -> int:
    """Write raw-grant and matched-pair group proportions."""
    args = parse_args()
    strict = read_group_classification(args.strict)

    raw_table = make_share_table(strict, "raw_treated_grants", "grant_id_harmonized")
    analysis_pairs = read_observable_pairs(args.panel)

    pair = read_pair_groups(args.anchor, args.strict)
    pair["pair_id"] = pair["pair_id"].astype(str).str.strip()
    pair = pair[pair["pair_id"].isin(analysis_pairs)].copy()
    matched_table = make_share_table(pair, "matched_pairs", "pair_id")

    out = pd.concat([raw_table, matched_table], ignore_index=True)
    out.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    summary = {
        "mapping_notes": SUMMARY_MAPPING_NOTES,
        "raw_total": int(strict["grant_id_harmonized"].nunique()),
        "matched_pairs_total": int(pair["pair_id"].nunique()),
        "matched_pairs_source": MATCHED_SOURCE_NOTE,
        "table_out": str(args.table_out),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_30] wrote {args.table_out}")
    print(f"[did_30] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
