"""Build the zero-filled, long event-study panel for the DiD analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import OUTPUT_DIR


DEFAULT_ANCHOR_PATH = OUTPUT_DIR / "did_investigator_anchor_table.csv"
DEFAULT_PUBLICATIONS_PATH = OUTPUT_DIR / "did_publications.csv"
DEFAULT_CACHE_DIR = OUTPUT_DIR / "did_pubs_cache"
DEFAULT_PANEL_PATH = OUTPUT_DIR / "did_panel_long.csv"
DEFAULT_SUMMARY_PATH = OUTPUT_DIR / "did_panel_build_summary.json"

K_LOW_DEFAULT = -3
K_HIGH_DEFAULT = 1
ANCHOR_REQUIRED_COLS = ["investigator_key", "pair_id", "side", "role", "agency", "researcher_id", "anchor_year", "anchor_month", "anchor_ym"]
PANEL_OUTPUT_COLS = [
    "investigator_key",
    "pair_id",
    "side",
    "treated",
    "role",
    "agency",
    "researcher_id",
    "k",
    "anchor_year",
    "anchor_month",
    "calendar_year_mid",
    "calendar_month_mid",
    "bin_start_idx",
    "bin_end_idx",
    "observable_flag",
    "pub_count",
    "match_final_score",
    "match_warning",
    "num_candidates",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--anchor",
        type=Path,
        default=DEFAULT_ANCHOR_PATH,
        help="Required investigator anchor input.",
    )
    parser.add_argument(
        "--pubs",
        type=Path,
        default=DEFAULT_PUBLICATIONS_PATH,
        help="Preferred publications input; falls back to --cache-dir when absent or small.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Optional per-researcher publication cache fallback.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--k-low", type=int, default=K_LOW_DEFAULT)
    parser.add_argument("--k-high", type=int, default=K_HIGH_DEFAULT)
    parser.add_argument(
        "--today",
        type=str,
        default="",
        help="Override today's YYYY-MM-DD for observability window.",
    )
    parser.add_argument("--drop-month-imputed", action="store_true")
    return parser.parse_args()


def _aggregate_cache(cache_dir: Path) -> pd.DataFrame:
    frames = []
    for f in cache_dir.glob("*.csv"):
        try:
            df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
        except Exception:
            continue
        if df.empty:
            continue
        if "error" in df.columns and df["paper_id"].fillna("").eq("").all():
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_pubs(args: argparse.Namespace) -> pd.DataFrame:
    if args.pubs.exists() and args.pubs.stat().st_size > 200:
        df = pd.read_csv(args.pubs, dtype=str, keep_default_na=False, na_values=[""])
        return df
    return _aggregate_cache(args.cache_dir)


def _parse_pub_month(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pub_year"] = pd.to_numeric(out.get("year", ""), errors="coerce")
    date_parsed = pd.to_datetime(out.get("date", ""), errors="coerce")
    out["pub_month"] = date_parsed.dt.month
    out["month_imputed"] = out["pub_month"].isna().astype("int8")
    out.loc[out["pub_month"].isna(), "pub_month"] = 6  # mid-year
    out["pub_month"] = out["pub_month"].astype("int16")
    out["pub_year_fallback"] = date_parsed.dt.year
    out["pub_year"] = out["pub_year"].where(out["pub_year"].notna(), out["pub_year_fallback"])
    out = out.drop(columns=["pub_year_fallback"])
    return out


def _build_investigator_rows(
    anchor: pd.DataFrame, pubs: pd.DataFrame
) -> pd.DataFrame:
    anchor = anchor[anchor["researcher_id"].astype(str).str.strip() != ""].copy()
    anchor = anchor[anchor["anchor_ym"].notna() & (anchor["anchor_ym"] != "")].copy()
    anchor["anchor_year"] = pd.to_numeric(anchor["anchor_year"], errors="coerce")
    anchor["anchor_month"] = pd.to_numeric(anchor["anchor_month"], errors="coerce")
    anchor = anchor.dropna(subset=["anchor_year", "anchor_month"])

    pubs = pubs[pubs["researcher_id"].astype(str).str.strip() != ""].copy()
    pubs = _parse_pub_month(pubs)
    pubs = pubs.dropna(subset=["pub_year"])
    pubs["pub_year"] = pubs["pub_year"].astype(int)
    pubs["pub_month"] = pubs["pub_month"].astype(int)

    merged = anchor.merge(pubs, on="researcher_id", how="inner")

    if merged.empty:
        return merged.assign(
            relative_month=pd.Series(dtype="Int64"),
            k=pd.Series(dtype="Int64"),
        )

    merged["relative_month"] = (
        merged["pub_year"].astype(int) * 12 + merged["pub_month"].astype(int)
        - (merged["anchor_year"].astype(int) * 12 + merged["anchor_month"].astype(int))
    )
    merged["k"] = np.floor(merged["relative_month"] / 12.0).astype("int64")
    return merged


def _aggregate_counts(inv_pubs: pd.DataFrame) -> pd.DataFrame:
    if inv_pubs.empty:
        return pd.DataFrame(columns=["investigator_key", "k", "pub_count"])
    agg = inv_pubs.groupby(["investigator_key", "k"], dropna=False).size().reset_index(name="pub_count")
    return agg


def _expand_grid(anchor: pd.DataFrame, k_low: int, k_high: int) -> pd.DataFrame:
    anchor = anchor[anchor["researcher_id"].astype(str).str.strip() != ""].copy()
    anchor = anchor[anchor["anchor_ym"].notna() & (anchor["anchor_ym"] != "")].copy()
    bins = np.arange(k_low, k_high + 1)
    keys = anchor[["investigator_key", "pair_id", "side", "role", "agency",
                   "researcher_id", "anchor_year", "anchor_month",
                   "match_final_score", "match_warning", "num_candidates"]].drop_duplicates("investigator_key")
    keys["_key"] = 1
    grid = pd.DataFrame({"k": bins, "_key": 1})
    out = keys.merge(grid, on="_key").drop(columns=["_key"])
    return out


def _compute_observable(grid: pd.DataFrame, today_year: int, today_month: int) -> pd.DataFrame:
    grid = grid.copy()
    grid["anchor_year"] = pd.to_numeric(grid["anchor_year"], errors="coerce").astype("Int64")
    grid["anchor_month"] = pd.to_numeric(grid["anchor_month"], errors="coerce").astype("Int64")
    today_idx = today_year * 12 + today_month
    # bin start (in calendar months) = anchor + k*12 ; bin end = anchor + (k+1)*12 - 1
    grid["bin_start_idx"] = grid["anchor_year"] * 12 + grid["anchor_month"] + grid["k"] * 12
    grid["bin_end_idx"] = grid["bin_start_idx"] + 11
    grid["observable_flag"] = (grid["bin_end_idx"] <= today_idx).astype("int8")
    grid["calendar_year_mid"] = ((grid["bin_start_idx"] + 6 - 1) // 12).astype("Int64")
    grid["calendar_month_mid"] = (((grid["bin_start_idx"] + 5) % 12) + 1).astype("Int64")
    return grid


def main() -> int:
    args = _parse_args()

    anchor = pd.read_csv(args.anchor, dtype=str, keep_default_na=False, na_values=[""])
    missing_anchor = [c for c in ANCHOR_REQUIRED_COLS if c not in anchor.columns]
    if missing_anchor:
        raise ValueError(f"anchor missing required columns: {missing_anchor}")
    pubs = _load_pubs(args)
    print(f"[did_03] anchor_rows={len(anchor)} pubs_rows={len(pubs)}")

    inv_pubs = _build_investigator_rows(anchor, pubs)
    print(f"[did_03] investigator-publication rows after merge: {len(inv_pubs)}")
    if args.drop_month_imputed and "month_imputed" in inv_pubs.columns and not inv_pubs.empty:
        before = len(inv_pubs)
        inv_pubs = inv_pubs[inv_pubs["month_imputed"].astype(int) == 0].copy()
        print(f"[did_03] dropped month_imputed: {before - len(inv_pubs)} rows")

    counts = _aggregate_counts(inv_pubs)
    grid = _expand_grid(anchor, args.k_low, args.k_high)

    if args.today.strip():
        today = pd.Timestamp(args.today)
    else:
        today = pd.Timestamp.today()
    grid = _compute_observable(grid, int(today.year), int(today.month))
    grid["treated"] = (grid["side"] == "treated").astype("int8")

    panel = grid.merge(counts, on=["investigator_key", "k"], how="left")
    panel["pub_count"] = panel["pub_count"].fillna(0).astype(int)

    panel_used = panel[panel["observable_flag"] == 1].copy()

    for c in PANEL_OUTPUT_COLS:
        if c not in panel.columns:
            panel[c] = pd.NA

    panel[PANEL_OUTPUT_COLS].to_csv(args.out, index=False, encoding="utf-8-sig")

    summary = {
        "anchor_rows": int(len(anchor)),
        "pubs_rows": int(len(pubs)),
        "inv_pub_merge_rows": int(len(inv_pubs)),
        "panel_rows_all": int(len(panel)),
        "panel_rows_observable": int(len(panel_used)),
        "k_low": int(args.k_low),
        "k_high": int(args.k_high),
        "today": str(today.date()),
        "investigators_in_panel": int(panel["investigator_key"].nunique()),
        "treated_investigators": int(panel.loc[panel["treated"] == 1, "investigator_key"].nunique()),
        "control_investigators": int(panel.loc[panel["treated"] == 0, "investigator_key"].nunique()),
        "mean_pub_count": float(panel_used["pub_count"].mean() if not panel_used.empty else 0.0),
        "out_path": str(args.out),
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
