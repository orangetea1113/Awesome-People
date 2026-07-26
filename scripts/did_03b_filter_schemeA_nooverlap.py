"""Remove treated/control researcher overlap from Scheme A panels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from project_paths import OUTPUT_DIR


DEFAULT_PANELS = [
    (
        OUTPUT_DIR / "did_panel_long_schemeA.csv",
        OUTPUT_DIR / "did_panel_long_schemeA_noOverlapRID.csv",
    ),
    (
        OUTPUT_DIR / "did_panel_long_pre5_schemeA.csv",
        OUTPUT_DIR / "did_panel_long_pre5_schemeA_noOverlapRID.csv",
    ),
]
REQUIRED_PANEL_COLS = {"researcher_id", "treated", "investigator_key", "pair_id"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panel",
        type=Path,
        action="append",
        help=(
            "Input panel to filter. May be repeated. If omitted, filters the "
            "default Scheme A main and pre5 panels."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        action="append",
        help=(
            "Output no-overlap panel path. Must be provided the same number "
            "of times as --panel when --panel is used."
        ),
    )
    parser.add_argument(
        "--overlap-ids-out",
        type=Path,
        default=OUTPUT_DIR / "schemeA_overlap_researcher_ids.csv",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=OUTPUT_DIR / "did_schemeA_nooverlap_filter_summary.json",
    )
    parser.add_argument(
        "--compare-out",
        type=Path,
        default=OUTPUT_DIR / "did_schemeA_nooverlap_filter_compare.csv",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["drop_both_sides", "keep_treated_drop_control"],
        default="drop_both_sides",
        help="How to handle overlap researcher IDs.",
    )
    parser.add_argument(
        "--require-both-sides",
        action="store_true",
        help="If set, keep only pair_id that still have both treated and control rows after filtering.",
    )
    return parser.parse_args()


def panel_pairs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if not args.panel:
        return DEFAULT_PANELS
    if not args.out or len(args.panel) != len(args.out):
        raise ValueError("--out must be provided once for each --panel")
    return list(zip(args.panel, args.out))


def read_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    missing = sorted(REQUIRED_PANEL_COLS - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df["researcher_id"] = df["researcher_id"].astype(str).str.strip()
    df["treated"] = pd.to_numeric(df["treated"], errors="coerce")
    return df


def find_overlap_ids(panels: list[pd.DataFrame]) -> list[str]:
    combined = pd.concat(
        [p[["researcher_id", "treated"]].copy() for p in panels],
        ignore_index=True,
    )
    combined = combined[combined["researcher_id"] != ""].copy()
    side_counts = combined.groupby("researcher_id")["treated"].nunique()
    return sorted(side_counts[side_counts > 1].index.tolist())


def summarize(
    label: str,
    before: pd.DataFrame,
    after: pd.DataFrame,
    overlap_ids: set[str],
    policy: str,
    require_both_sides: bool,
) -> dict:
    before_pair_sides = before.groupby("pair_id")["treated"].nunique()
    after_pair_sides = after.groupby("pair_id")["treated"].nunique()
    return {
        "panel": label,
        "policy": policy,
        "require_both_sides": bool(require_both_sides),
        "overlap_researcher_ids_removed": int(len(overlap_ids)),
        "rows_before": int(len(before)),
        "rows_after": int(len(after)),
        "rows_removed": int(len(before) - len(after)),
        "investigators_before": int(before["investigator_key"].nunique()),
        "investigators_after": int(after["investigator_key"].nunique()),
        "investigators_removed": int(before["investigator_key"].nunique() - after["investigator_key"].nunique()),
        "pairs_before": int(before["pair_id"].nunique()),
        "pairs_after": int(after["pair_id"].nunique()),
        "pairs_removed": int(before["pair_id"].nunique() - after["pair_id"].nunique()),
        "pairs_with_both_sides_before": int((before_pair_sides == 2).sum()),
        "pairs_with_both_sides_after": int((after_pair_sides == 2).sum()),
        "pairs_single_side_after": int((after_pair_sides == 1).sum()),
        "treated_investigators_after": int(after.loc[after["treated"] == 1, "investigator_key"].nunique()),
        "control_investigators_after": int(after.loc[after["treated"] == 0, "investigator_key"].nunique()),
    }


def main() -> int:
    args = parse_args()
    pairs = panel_pairs(args)
    panels = [(in_path, out_path, read_panel(in_path)) for in_path, out_path in pairs]

    overlap_ids = set(find_overlap_ids([p for _, _, p in panels]))
    pd.DataFrame({"researcher_id": sorted(overlap_ids)}).to_csv(
        args.overlap_ids_out,
        index=False,
        encoding="utf-8-sig",
    )

    summaries = []
    for in_path, out_path, panel in panels:
        treated_is_control = panel["treated"].eq(0)
        overlap_mask = panel["researcher_id"].isin(overlap_ids)
        if args.policy == "drop_both_sides":
            filtered = panel[~overlap_mask].copy()
        else:
            drop_control_overlap = overlap_mask & treated_is_control
            filtered = panel[~drop_control_overlap].copy()
        if args.require_both_sides:
            side_per_pair = filtered.groupby("pair_id")["treated"].nunique()
            keep_pairs = set(side_per_pair[side_per_pair == 2].index.tolist())
            filtered = filtered[filtered["pair_id"].isin(keep_pairs)].copy()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        filtered.to_csv(out_path, index=False, encoding="utf-8-sig")
        summaries.append(
            summarize(
                in_path.name,
                panel,
                filtered,
                overlap_ids,
                policy=args.policy,
                require_both_sides=args.require_both_sides,
            )
        )
        print(
            f"[did_03b] {in_path.name}: rows {len(panel)} -> {len(filtered)}, "
            f"investigators {panel['investigator_key'].nunique()} -> {filtered['investigator_key'].nunique()}, "
            f"pairs {panel['pair_id'].nunique()} -> {filtered['pair_id'].nunique()} "
            f"-> {out_path}"
        )

    compare = pd.DataFrame(summaries)
    compare.to_csv(args.compare_out, index=False, encoding="utf-8-sig")
    summary = {
        "overlap_ids_out": str(args.overlap_ids_out),
        "overlap_researcher_ids": int(len(overlap_ids)),
        "panels": summaries,
    }
    args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[did_03b] overlap researcher_ids: {len(overlap_ids)} -> {args.overlap_ids_out}")
    print(f"[did_03b] wrote {args.compare_out}")
    print(f"[did_03b] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
