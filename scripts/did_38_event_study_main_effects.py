"""Estimate event-study DiD for cancelled and reinstated groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from did_common import read_observable_panel, read_pair_groups
from project_paths import OUTPUT_DIR

PANEL_CSV = OUTPUT_DIR / "did_panel_long_schemeA_keepTreatedCleanPair.csv"
ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
STRICT_CSV = OUTPUT_DIR / "treated_grant_cancel_type_classification_strict.csv"

TABLE_OUT = OUTPUT_DIR / "did_38_event_study_table.csv"
SUMMARY_OUT = OUTPUT_DIR / "did_38_event_study_summary.json"
TARGET_GROUPS = ("Cancelled", "Reinstated")
REQUIRED_PANEL_COLS = ["pub_count", "k", "treated", "calendar_year_mid", "investigator_key", "pair_id"]


def parse_args() -> argparse.Namespace:
    """Parse input and output paths plus event-study window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_CSV)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    parser.add_argument("--strict", type=Path, default=STRICT_CSV)
    parser.add_argument("--lead-max", type=int, default=5, help="Maximum pre-period lead in event time.")
    parser.add_argument("--lag-max", type=int, default=3, help="Maximum post-period lag in event time.")
    parser.add_argument(
        "--fe-unit",
        choices=["pair", "investigator"],
        default="pair",
        help="Fixed-effect unit for event-study models.",
    )
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    return parser.parse_args()


def _sanitize_term(prefix: str, k: int) -> str:
    if k < 0:
        return f"{prefix}_m{abs(k)}"
    return f"{prefix}_p{k}"


def _joint_zero_wald(result: object, terms: list[str]) -> dict[str, object]:
    coef = result.coef()
    vcov = np.asarray(result._vcov)
    names = list(coef.index)
    idx = [names.index(t) for t in terms if t in names]
    if len(idx) == 0:
        return {"n_terms": 0, "error": "no terms found in model"}
    b = coef.iloc[idx].to_numpy(dtype=float)
    v = vcov[np.ix_(idx, idx)]
    try:
        stat = float(b.T @ np.linalg.pinv(v) @ b)
    except Exception as exc:  # pragma: no cover - fallback guard
        return {"n_terms": len(idx), "error": str(exc)}
    df = len(idx)
    return {
        "n_terms": df,
        "statistic": stat,
        "df": df,
        "pvalue": float(1.0 - chi2.cdf(stat, df=df)),
    }


def main() -> int:
    """Fit pooled dynamic effects for cancelled and reinstated treated units."""
    args = parse_args()
    try:
        from pyfixest.estimation import feols
    except Exception as exc:
        print(f"[did_38] pyfixest not installed: {exc}")
        return 2

    pair_group = read_pair_groups(args.anchor, args.strict)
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
    panel["pair_id"] = panel["pair_id"].astype(str).str.strip()

    d = panel.merge(pair_group[["pair_id", "group"]], on="pair_id", how="left")
    d["group"] = d["group"].fillna("Other/Unknown")
    d = d[d["group"].isin(TARGET_GROUPS)].copy()

    window = [k for k in range(-args.lead_max, args.lag_max + 1) if k != -1]
    term_specs: list[tuple[str, str, int]] = []
    for group_name, prefix in [(TARGET_GROUPS[0], "cancel"), (TARGET_GROUPS[1], "rein")]:
        g_mask = d["group"].eq(group_name).astype(int)
        for k in window:
            term = _sanitize_term(prefix, k)
            d[term] = d["treated"] * g_mask * (d["k"] == k).astype(int)
            if float(d[term].sum()) > 0:
                term_specs.append((group_name, term, k))

    if len(term_specs) == 0:
        print("[did_38] no non-empty event terms in selected window.")
        return 1

    rhs_terms = [term for _, term, _ in term_specs]
    fe_block = "pair_id + calendar_year_mid" if args.fe_unit == "pair" else "investigator_key + calendar_year_mid"
    model = feols(
        f"pub_count ~ {' + '.join(rhs_terms)} | {fe_block}",
        data=d,
        vcov={"CRV1": "pair_id"},
    )

    ci = model.confint()
    rows: list[dict[str, object]] = []
    for group_name, term, k in term_specs:
        rows.append(
            {
                "group": group_name,
                "k": int(k),
                "term": term,
                "beta": float(model.coef().get(term, np.nan)),
                "se": float(model.se().get(term, np.nan)),
                "pval": float(model.pvalue().get(term, np.nan)),
                "ci_lo": float(ci.loc[term].iloc[0]) if term in ci.index else np.nan,
                "ci_hi": float(ci.loc[term].iloc[1]) if term in ci.index else np.nan,
                "is_pre": int(k < 0),
                "n_obs": int(model._N),
            }
        )

    table = pd.DataFrame(rows).sort_values(["group", "k"]).reset_index(drop=True)
    table.to_csv(args.table_out, index=False, encoding="utf-8-sig")

    leads_cancel = [t for g, t, k in term_specs if g == TARGET_GROUPS[0] and k < 0]
    leads_rein = [t for g, t, k in term_specs if g == TARGET_GROUPS[1] and k < 0]
    summary = {
        "fe_unit": args.fe_unit,
        "event_window": {"lead_max": args.lead_max, "lag_max": args.lag_max, "reference_period": -1},
        "n_obs": int(model._N),
        "n_pairs": int(d["pair_id"].nunique()),
        "n_investigators": int(d["investigator_key"].nunique()),
        "n_terms": len(term_specs),
        "pretrend_wald": {
            "cancelled_leads_zero": _joint_zero_wald(model, leads_cancel),
            "reinstated_leads_zero": _joint_zero_wald(model, leads_rein),
        },
        "table_out": str(args.table_out),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[did_38] wrote {args.table_out}")
    print(f"[did_38] wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
