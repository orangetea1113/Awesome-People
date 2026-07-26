"""Estimate treatment heterogeneity using available PI characteristics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_common import format_regression_result, read_observable_panel
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
PI_CSV = OUTPUT_DIR / "did_pi_characteristics.csv"

TABLE_OUT = OUTPUT_DIR / "did_35_heterogeneity_extension_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_35_heterogeneity_extension_summary.json"
REQUIRED_PANEL_COLS = ["pub_count", "k", "treated", "calendar_year_mid", "investigator_key", "pair_id", "researcher_id"]
USNEWS_RANK_LOW_COL = "usnews_rank_low"
USNEWS_RANKED_COL = "is_usnews_ranked"


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--pi", type=Path, default=PI_CSV)
    parser.add_argument(
        "--fe-unit",
        choices=["pair", "investigator"],
        default="pair",
        help="Fixed-effect unit in heterogeneity regressions.",
    )
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def main() -> int:
    """Estimate one interaction model per available moderator."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_35] pyfixest not installed: {exc}")
        return 2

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
    panel["treat_post"] = panel["treated"] * panel["post"]
    panel["researcher_id"] = panel["researcher_id"].astype(str).str.strip()

    pi = pd.read_csv(args.pi, dtype=str, keep_default_na=False, na_values=[""])
    pi["researcher_id"] = pi["researcher_id"].astype(str).str.strip()

    mods: dict[str, pd.Series] = {}
    if "is_r1" in pi.columns:
        mods["is_r1"] = pd.to_numeric(pi["is_r1"], errors="coerce").fillna(0.0)
    if USNEWS_RANK_LOW_COL in pi.columns:
        rank_low = pd.to_numeric(pi[USNEWS_RANK_LOW_COL], errors="coerce")
        mods["usnews_top20"] = (rank_low.notna() & (rank_low <= 20)).astype(float)
        mods["usnews_top50"] = (rank_low.notna() & (rank_low <= 50)).astype(float)
    if USNEWS_RANKED_COL in pi.columns:
        mods["usnews_ranked_any"] = pd.to_numeric(pi[USNEWS_RANKED_COL], errors="coerce").fillna(0.0)
    if "seniority_bin" in pi.columns:
        mods["junior"] = pi["seniority_bin"].astype(str).str.lower().eq("junior").astype(float)

    pi_mod = pi[["researcher_id"]].copy()
    for k, v in mods.items():
        pi_mod[f"mod_{k}"] = v

    d = panel.merge(pi_mod.drop_duplicates("researcher_id"), on="researcher_id", how="left")

    rows = []
    errors: dict[str, str] = {}
    fe_block = "pair_id + calendar_year_mid" if args.fe_unit == "pair" else "investigator_key + calendar_year_mid"
    for k in mods.keys():
        col = f"mod_{k}"
        dd = d.copy()
        dd[col] = pd.to_numeric(dd[col], errors="coerce").fillna(0.0)
        dd["mod_post"] = dd[col] * dd["post"]
        dd["treat_post_x_mod"] = dd["treat_post"] * dd[col]
        # mod_post controls for the moderator-specific post-period trend so that
        # treat_post_x_mod isolates the treatment-effect difference, not a shared
        # time trend among (e.g.) junior researchers. The moderator main effect is
        # absorbed by investigator FE; under pair FE it varies within pair, so we
        # add it explicitly.
        mod_main = f" + {col}" if args.fe_unit == "pair" else ""
        try:
            r = feols(
                f"pub_count ~ treat_post + mod_post + treat_post_x_mod{mod_main} | {fe_block}",
                data=dd,
                vcov={"CRV1": "pair_id"},
            )
            rows.append(format_regression_result(r, {"moderator": k}, "treat_post"))
            rows.append(format_regression_result(r, {"moderator": k}, "mod_post"))
            rows.append(format_regression_result(r, {"moderator": k}, "treat_post_x_mod"))
        except Exception as exc:
            errors[k] = str(exc)

    table = pd.DataFrame(rows)
    table.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    missing_demographics = []
    for c in ["gender", "sex", "race", "ethnicity"]:
        if c not in [x.lower() for x in pi.columns]:
            missing_demographics.append(c)

    summary = {
        "n_rows_panel": int(len(d)),
        "n_pairs": int(d["pair_id"].nunique()),
        "n_investigators": int(d["investigator_key"].nunique()),
        "fe_unit": args.fe_unit,
        "model_spec": "pub_count ~ treat_post + mod_post + treat_post_x_mod (+ mod under pair FE) | FE, cluster by pair_id",
        "moderators_estimated": list(mods.keys()),
        "missing_demographic_fields": missing_demographics,
        "demographic_note": "Race/gender heterogeneity not estimated because no corresponding fields were found in did_pi_characteristics.csv.",
        "errors": errors,
        "table_out": str(args.table_out),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_35] wrote {args.table_out}")
    print(f"[did_35] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
