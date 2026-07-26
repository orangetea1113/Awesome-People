"""Merge publication-level flags into enriched publication table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from project_paths import OUTPUT_DIR


DEFAULT_PUBLICATIONS_PATH = OUTPUT_DIR / "did_publications_with_abstract_and_category.csv"
DEFAULT_FLAGS_PATH = OUTPUT_DIR / "step2_publication_type_flags_by_paper.csv"
DEFAULT_OUTPUT_PATH = OUTPUT_DIR / "did_publications_enriched_master.csv"
FLAG_COLS = ["published_status", "is_preprint"]


def _nonblank_unique_papers(df: pd.DataFrame, col: str) -> int:
    if col not in df.columns:
        return 0
    mask = df[col].fillna("").astype(str).str.strip() != ""
    return int(df.loc[mask, "paper_id"].replace("", pd.NA).dropna().nunique())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in-csv",
        type=Path,
        default=DEFAULT_PUBLICATIONS_PATH,
        help="Required enriched publication input.",
    )
    parser.add_argument(
        "--flags-csv",
        type=Path,
        default=DEFAULT_FLAGS_PATH,
        help="Required paper-level publication flags input.",
    )
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    publications = pd.read_csv(args.in_csv, dtype=str, low_memory=False)
    flags = pd.read_csv(args.flags_csv, dtype=str, low_memory=False)

    if "paper_id" not in publications.columns or "paper_id" not in flags.columns:
        raise ValueError("both inputs must contain paper_id")

    flag_columns = [column for column in ["paper_id", *FLAG_COLS] if column in flags.columns]
    flags = flags[flag_columns].copy()
    flags["paper_id"] = flags["paper_id"].fillna("").astype(str).str.strip()
    flags = flags[flags["paper_id"] != ""].drop_duplicates("paper_id", keep="last")

    for column in FLAG_COLS:
        if column not in publications.columns:
            publications[column] = ""
        publications[column] = publications[column].fillna("").astype(str)
    publications["paper_id"] = (
        publications["paper_id"].fillna("").astype(str).str.strip()
    )

    merged = publications.merge(
        flags, on="paper_id", how="left", suffixes=("", "_new")
    )
    for column in FLAG_COLS:
        new_column = f"{column}_new"
        if new_column in merged.columns:
            merged[column] = merged[column].where(
                merged[column].str.strip() != "",
                merged[new_column].fillna("").astype(str),
            )
            merged.drop(columns=[new_column], inplace=True)

    merged.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    up = merged["paper_id"].replace("", pd.NA).dropna().nunique()
    cat = _nonblank_unique_papers(merged, "category_for")
    pre = _nonblank_unique_papers(merged, "is_preprint")
    pub = _nonblank_unique_papers(merged, "published_status")

    print(f"[did_02d] wrote {args.out_csv}")
    print(f"[did_02d] unique_papers={int(up)} with_category={int(cat)} with_is_preprint={int(pre)} with_published_status={int(pub)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

