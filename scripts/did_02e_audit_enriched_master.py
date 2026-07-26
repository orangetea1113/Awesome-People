"""Audit final enriched publication master table coverage."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from project_paths import OUTPUT_DIR


DEFAULT_MASTER_PATH = OUTPUT_DIR / "did_publications_enriched_master.csv"
DEFAULT_AUDIT_PATH = OUTPUT_DIR / "step2_enriched_master_coverage_audit.json"
AUDIT_COLUMNS = [
    "paper_id",
    "category_for",
    "category_for_4digit",
    "published_status",
    "is_preprint",
    "abstract",
]


def _uniq_nonempty(df: pd.DataFrame, col: str) -> int:
    return (
        df.loc[df[col].str.strip() != "", "paper_id"]
        .replace("", pd.NA)
        .dropna()
        .nunique()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in-csv",
        type=Path,
        default=DEFAULT_MASTER_PATH,
        help="Required enriched publication master input.",
    )
    parser.add_argument("--out-json", type=Path, default=DEFAULT_AUDIT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.in_csv, dtype=str, low_memory=False)
    for column in AUDIT_COLUMNS:
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)
    df["paper_id"] = df["paper_id"].str.strip()

    uniq_papers = df["paper_id"].replace("", pd.NA).dropna().nunique()
    with_category = _uniq_nonempty(df, "category_for")
    with_4digit = _uniq_nonempty(df, "category_for_4digit")
    with_pub_status = _uniq_nonempty(df, "published_status")
    with_preprint = _uniq_nonempty(df, "is_preprint")
    with_abstract = _uniq_nonempty(df, "abstract")

    type_counts = (
        df["published_status"]
        .str.strip()
        .replace("", "missing")
        .value_counts(dropna=False)
        .to_dict()
    )
    preprint_counts = (
        df["is_preprint"]
        .str.strip()
        .replace("", "missing")
        .value_counts(dropna=False)
        .to_dict()
    )

    out = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_csv": str(args.in_csv),
        "rows": int(len(df)),
        "unique_papers": int(uniq_papers),
        "coverage": {
            "category_for": {
                "unique_papers": int(with_category),
                "pct": round((100 * with_category / uniq_papers) if uniq_papers else 0.0, 2),
            },
            "category_for_4digit": {
                "unique_papers": int(with_4digit),
                "pct": round((100 * with_4digit / uniq_papers) if uniq_papers else 0.0, 2),
            },
            "published_status": {
                "unique_papers": int(with_pub_status),
                "pct": round((100 * with_pub_status / uniq_papers) if uniq_papers else 0.0, 2),
            },
            "is_preprint": {
                "unique_papers": int(with_preprint),
                "pct": round((100 * with_preprint / uniq_papers) if uniq_papers else 0.0, 2),
            },
            "abstract": {
                "unique_papers": int(with_abstract),
                "pct": round((100 * with_abstract / uniq_papers) if uniq_papers else 0.0, 2),
            },
        },
        "published_status_counts": type_counts,
        "is_preprint_counts": preprint_counts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[did_02e] wrote {args.out_json}")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

