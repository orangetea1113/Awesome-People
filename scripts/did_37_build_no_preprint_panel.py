"""Build the analysis panel with preprints excluded from publication counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import OUTPUT_DIR

PANEL_IN = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
PUBS_IN = OUTPUT_DIR / "did_publications.csv"
PANEL_OUT = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair_noPreprint.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_37_preprint_stats.json"


def parse_args() -> argparse.Namespace:
    """Parse panel, publication, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-in", type=Path, default=PANEL_IN)
    parser.add_argument("--pubs-in", type=Path, default=PUBS_IN)
    parser.add_argument("--panel-out", type=Path, default=PANEL_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def parse_year_month(publications: pd.DataFrame) -> pd.DataFrame:
    """Derive publication year and month, imputing missing months to June."""
    out = publications.copy()
    out["pub_year"] = pd.to_numeric(out.get("year", ""), errors="coerce")
    d = pd.to_datetime(out.get("date", ""), errors="coerce")
    out["pub_month"] = d.dt.month
    out.loc[out["pub_month"].isna(), "pub_month"] = 6
    out["pub_month"] = pd.to_numeric(out["pub_month"], errors="coerce")
    out["pub_year"] = out["pub_year"].where(out["pub_year"].notna(), d.dt.year)
    return out


def main() -> int:
    """Count non-preprints by event year and rebuild the panel."""
    args = parse_args()

    panel = pd.read_csv(args.panel_in, dtype=str, keep_default_na=False, na_values=[""])
    for c in ["anchor_year", "anchor_month", "k"]:
        panel[c] = pd.to_numeric(panel[c], errors="coerce")
    panel = panel.dropna(subset=["investigator_key", "researcher_id", "anchor_year", "anchor_month", "k"]).copy()
    panel["investigator_key"] = panel["investigator_key"].astype(str).str.strip()
    panel["researcher_id"] = panel["researcher_id"].astype(str).str.strip()
    panel["anchor_year"] = panel["anchor_year"].astype(int)
    panel["anchor_month"] = panel["anchor_month"].astype(int)
    panel["k"] = panel["k"].astype(int)

    inv = panel[["investigator_key", "researcher_id", "anchor_year", "anchor_month"]].drop_duplicates("investigator_key")
    rid_set = set(inv["researcher_id"].astype(str).tolist())

    total_rows = 0
    total_preprint_rows = 0
    total_rows_panel_rids = 0
    total_preprint_rows_panel_rids = 0
    total_unique_papers = set()
    total_preprint_unique_papers = set()
    panel_unique_papers = set()
    panel_preprint_unique_papers = set()

    agg_parts = []
    usecols = ["researcher_id", "paper_id", "type", "year", "date"]
    for ch in pd.read_csv(args.pubs_in, dtype=str, keep_default_na=False, na_values=[""], usecols=usecols, chunksize=400000):
        ch["researcher_id"] = ch["researcher_id"].astype(str).str.strip()
        ch["paper_id"] = ch["paper_id"].astype(str).str.strip()
        typ = ch["type"].astype(str).str.strip().str.lower()

        total_rows += len(ch)
        total_preprint_rows += int(typ.eq("preprint").sum())
        total_unique_papers.update(ch.loc[ch["paper_id"] != "", "paper_id"].tolist())
        total_preprint_unique_papers.update(ch.loc[(typ.eq("preprint")) & (ch["paper_id"] != ""), "paper_id"].tolist())

        ch = ch[ch["researcher_id"].isin(rid_set)].copy()
        if ch.empty:
            continue

        typ_panel = ch["type"].astype(str).str.strip().str.lower()
        total_rows_panel_rids += len(ch)
        total_preprint_rows_panel_rids += int(typ_panel.eq("preprint").sum())
        panel_unique_papers.update(ch.loc[ch["paper_id"] != "", "paper_id"].tolist())
        panel_preprint_unique_papers.update(ch.loc[(typ_panel.eq("preprint")) & (ch["paper_id"] != ""), "paper_id"].tolist())

        ch = ch[typ_panel != "preprint"].copy()
        if ch.empty:
            continue
        ch = parse_year_month(ch)
        ch = ch.dropna(subset=["pub_year", "pub_month"]).copy()
        if ch.empty:
            continue
        ch["pub_year"] = ch["pub_year"].astype(int)
        ch["pub_month"] = ch["pub_month"].astype(int)
        merged = inv.merge(ch[["researcher_id", "pub_year", "pub_month"]], on="researcher_id", how="inner")
        if merged.empty:
            continue
        rel_month = merged["pub_year"] * 12 + merged["pub_month"] - (merged["anchor_year"] * 12 + merged["anchor_month"])
        merged["k"] = np.floor(rel_month / 12.0).astype(int)
        g = merged.groupby(["investigator_key", "k"], as_index=False).size().rename(columns={"size": "pub_count_no_preprint"})
        agg_parts.append(g)

    if agg_parts:
        agg = pd.concat(agg_parts, ignore_index=True).groupby(["investigator_key", "k"], as_index=False)["pub_count_no_preprint"].sum()
    else:
        agg = pd.DataFrame(columns=["investigator_key", "k", "pub_count_no_preprint"])

    out = panel.merge(agg, on=["investigator_key", "k"], how="left")
    out["pub_count"] = pd.to_numeric(out["pub_count_no_preprint"], errors="coerce").fillna(0).astype(int)
    out = out.drop(columns=["pub_count_no_preprint"], errors="ignore")

    orig_cols = pd.read_csv(args.panel_in, dtype=str, nrows=1).columns.tolist()
    for c in orig_cols:
        if c not in out.columns:
            out[c] = ""
    out = out[orig_cols]
    out.to_csv(args.panel_out, index=False, encoding="utf-8-sig")

    summary = {
        "panel_in": str(args.panel_in),
        "panel_out": str(args.panel_out),
        "pubs_in": str(args.pubs_in),
        "rows_total_publications": int(total_rows),
        "rows_preprint_publications": int(total_preprint_rows),
        "share_preprint_rows_total": float(total_preprint_rows / total_rows) if total_rows else 0.0,
        "unique_papers_total": int(len(total_unique_papers)),
        "unique_papers_preprint": int(len(total_preprint_unique_papers)),
        "share_preprint_unique_papers_total": float(len(total_preprint_unique_papers) / len(total_unique_papers))
        if total_unique_papers
        else 0.0,
        "rows_panel_researcher_publications": int(total_rows_panel_rids),
        "rows_panel_researcher_preprint_publications": int(total_preprint_rows_panel_rids),
        "share_preprint_rows_panel_researchers": float(total_preprint_rows_panel_rids / total_rows_panel_rids)
        if total_rows_panel_rids
        else 0.0,
        "unique_papers_panel_researchers": int(len(panel_unique_papers)),
        "unique_papers_preprint_panel_researchers": int(len(panel_preprint_unique_papers)),
        "share_preprint_unique_papers_panel_researchers": float(len(panel_preprint_unique_papers) / len(panel_unique_papers))
        if panel_unique_papers
        else 0.0,
        "panel_rows_out": int(len(out)),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_37] wrote {args.panel_out}")
    print(f"[did_37] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
