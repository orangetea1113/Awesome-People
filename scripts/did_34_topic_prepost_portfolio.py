"""Estimate pre/post topic-portfolio changes for cancelled pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from did_common import format_regression_result, read_observable_panel, read_pair_groups
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"
MASTER_CSV = OUTPUT_DIR / "did_publications_enriched_master.csv"

PANEL_OUT = OUTPUT_DIR / "did_34_topic_prepost_panel.csv"
TABLE_OUT = OUTPUT_DIR / "did_34_topic_prepost_effects.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_34_topic_prepost_summary.json"
REQUIRED_PANEL_COLS = ["k", "treated", "calendar_year_mid", "investigator_key", "pair_id", "researcher_id"]
TOPIC_OUTCOMES = ["delta_n_topics", "delta_sdi", "overlap_prop_former"]


def parse_args() -> argparse.Namespace:
    """Parse portfolio inputs, outputs, and preprint handling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    parser.add_argument("--strict", type=Path, default=STRICT_CSV)
    parser.add_argument("--master", type=Path, default=MASTER_CSV)
    parser.add_argument("--panel-out", type=Path, default=PANEL_OUT)
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    parser.add_argument("--exclude-preprint", action="store_true", default=False)
    return parser.parse_args()


def simpson_diversity(counts: np.ndarray) -> float:
    """Calculate one minus the sum of squared topic shares."""
    total = float(counts.sum())
    if total <= 0:
        return np.nan
    p = counts / total
    return float(1.0 - np.sum(p ** 2))


def compute_portfolio_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each researcher's pre/post topic portfolio."""
    rows = []
    for rid, g in df.groupby("researcher_id"):
        pre = g[g["period"] == "pre"][["topic_code", "mentions"]].copy()
        post = g[g["period"] == "post"][["topic_code", "mentions"]].copy()

        pre_set = set(pre["topic_code"].astype(str).tolist())
        post_set = set(post["topic_code"].astype(str).tolist())

        n_topics_pre = len(pre_set)
        n_topics_post = len(post_set)
        overlap = len(pre_set.intersection(post_set))
        overlap_prop_former = (overlap / n_topics_pre) if n_topics_pre > 0 else np.nan

        sdi_pre = simpson_diversity(pre["mentions"].to_numpy(dtype=float)) if not pre.empty else np.nan
        sdi_post = simpson_diversity(post["mentions"].to_numpy(dtype=float)) if not post.empty else np.nan

        rows.append(
            {
                "researcher_id": rid,
                "n_topics_pre": float(n_topics_pre),
                "n_topics_post": float(n_topics_post),
                "delta_n_topics": float(n_topics_post - n_topics_pre),
                "sdi_pre": sdi_pre,
                "sdi_post": sdi_post,
                "delta_sdi": float(sdi_post - sdi_pre) if pd.notna(sdi_pre) and pd.notna(sdi_post) else np.nan,
                "overlap_prop_former": overlap_prop_former,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    """Build topic metrics and estimate paired cancelled-group effects."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_34] pyfixest not installed: {exc}")
        return 2

    pair_group = read_pair_groups(args.anchor, args.strict)
    panel = read_observable_panel(
        args.panel,
        ["k", "treated", "observable_flag", "calendar_year_mid"],
    )
    missing = [c for c in REQUIRED_PANEL_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"missing required panel columns: {missing}")
    panel = panel.dropna(subset=REQUIRED_PANEL_COLS).copy()
    panel["k"] = panel["k"].astype(int)
    panel["treated"] = panel["treated"].astype(int)
    panel["calendar_year_mid"] = panel["calendar_year_mid"].astype(int)
    panel["pair_id"] = panel["pair_id"].astype(str).str.strip()
    panel["researcher_id"] = panel["researcher_id"].astype(str).str.strip()
    panel = panel.merge(pair_group[["pair_id", "group"]], on="pair_id", how="left")
    panel["group"] = panel["group"].fillna("Other/Unknown")

    panel = panel[panel["group"] == "Cancelled"].copy()

    pre_map = panel[panel["k"].isin([-3, -2])][["researcher_id", "calendar_year_mid"]].drop_duplicates()
    pre_map = pre_map.rename(columns={"calendar_year_mid": "year"})
    pre_map["period"] = "pre"

    post_map = panel[panel["k"] >= 0][["researcher_id", "calendar_year_mid"]].drop_duplicates()
    post_map = post_map.rename(columns={"calendar_year_mid": "year"})
    post_map["period"] = "post"

    yp = pd.concat([pre_map, post_map], ignore_index=True)
    yp["year"] = pd.to_numeric(yp["year"], errors="coerce")
    yp = yp.dropna(subset=["researcher_id", "year"]).copy()
    yp["year"] = yp["year"].astype(int)

    rid_set = set(yp["researcher_id"].astype(str).unique().tolist())
    year_set = set(yp["year"].astype(int).unique().tolist())

    parts = []
    usecols = ["researcher_id", "year", "category_for_4digit", "type"]
    for ch in pd.read_csv(args.master, dtype=str, keep_default_na=False, na_values=[""], usecols=usecols, chunksize=250000):
        ch["researcher_id"] = ch["researcher_id"].astype(str).str.strip()
        ch = ch[ch["researcher_id"].isin(rid_set)].copy()
        if ch.empty:
            continue
        if args.exclude_preprint:
            ch = ch[ch["type"].astype(str).str.lower() != "preprint"].copy()
            if ch.empty:
                continue
        ch["year"] = pd.to_numeric(ch["year"], errors="coerce")
        ch = ch[ch["year"].isin(list(year_set))].copy()
        if ch.empty:
            continue
        ch = ch[ch["category_for_4digit"].astype(str).str.strip() != ""].copy()
        if ch.empty:
            continue
        ch["topic_code"] = (
            ch["category_for_4digit"]
            .astype(str)
            .str.split(";")
            .apply(lambda xs: [x.strip() for x in xs if str(x).strip() != ""])
        )
        ch = ch.explode("topic_code")
        ch["topic_code"] = ch["topic_code"].astype(str).str.strip()
        ch = ch[ch["topic_code"].str.fullmatch(r"\d{4}")].copy()
        if ch.empty:
            continue
        g = (
            ch.groupby(["researcher_id", "year", "topic_code"], as_index=False)
            .size()
            .rename(columns={"size": "mentions"})
        )
        parts.append(g)

    if not parts:
        print("[did_34] no topic rows after filters")
        return 3

    topic = pd.concat(parts, ignore_index=True)
    topic = topic.groupby(["researcher_id", "year", "topic_code"], as_index=False)["mentions"].sum()

    topic = topic.merge(yp, on=["researcher_id", "year"], how="inner")
    topic_period = (
        topic.groupby(["researcher_id", "period", "topic_code"], as_index=False)["mentions"]
        .sum()
    )

    metrics = compute_portfolio_metrics(topic_period)

    inv_meta = panel[["researcher_id", "investigator_key", "pair_id", "treated"]].drop_duplicates("researcher_id")
    d = metrics.merge(inv_meta, on="researcher_id", how="left")
    d.to_csv(args.panel_out, index=False, encoding="utf-8-sig")

    rows = []
    for outcome in TOPIC_OUTCOMES:
        dm = d.dropna(subset=[outcome]).copy()
        if dm.empty:
            continue
        r = feols(
            f"{outcome} ~ treated | pair_id",
            data=dm,
            vcov={"CRV1": "pair_id"},
        )
        rows.append(
            format_regression_result(
                r,
                {"model": "cancelled_prepost_pair_fe", "outcome": outcome},
                "treated",
            )
        )

    effects = pd.DataFrame(rows)
    effects.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    means = (
        d.groupby("treated", as_index=False)[
            ["n_topics_pre", "n_topics_post", "delta_n_topics", "sdi_pre", "sdi_post", "delta_sdi", "overlap_prop_former"]
        ]
        .mean(numeric_only=True)
    )
    means["treated"] = means["treated"].astype(int)

    design = {
        "pre_window_k": [-3, -2],
        "post_window_k": "k >= 0",
        "topic_level": "4-digit Dimensions",
        "main_group": "Cancelled pairs only",
    }
    if args.exclude_preprint:
        design = {"exclude_preprint": True, **design}

    summary = {
        "design": design,
        "sample": {
            "n_pairs": int(d["pair_id"].nunique()),
            "n_investigators": int(d["investigator_key"].nunique()),
            "n_researchers_with_metrics": int(len(d)),
        },
        "means_by_treated": means.to_dict(orient="records"),
        "panel_out": str(args.panel_out),
        "effects_out": str(args.table_out),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_34] wrote {args.panel_out}")
    print(f"[did_34] wrote {args.table_out}")
    print(f"[did_34] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
