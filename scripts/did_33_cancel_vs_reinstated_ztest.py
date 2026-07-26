"""Compare separate cancelled and reinstated estimates with a z-test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from project_paths import OUTPUT_DIR

IN_TABLE = OUTPUT_DIR / "did_31_main_effects_table.csv"
OUT_JSON = OUTPUT_DIR / "did_33_cancel_vs_reinstated_ztest.json"
TARGET_ROWS = {
    "cancelled_only": ("cancelled_only_sample", "treat_post"),
    "reinstated_only": ("reinstated_only_sample", "treat_post"),
}
REQUIRED_TABLE_COLS = ["model", "term", "beta", "se"]


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-table", type=Path, default=IN_TABLE)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    return parser.parse_args()


def main() -> int:
    """Calculate and write the two-sided separate-estimate z-test."""
    args = parse_args()
    tab = pd.read_csv(args.in_table)
    missing = [c for c in REQUIRED_TABLE_COLS if c not in tab.columns]
    if missing:
        raise ValueError(f"missing required columns in input table: {missing}")
    c_model, c_term = TARGET_ROWS["cancelled_only"]
    r_model, r_term = TARGET_ROWS["reinstated_only"]
    c = tab[(tab["model"] == c_model) & (tab["term"] == c_term)]
    r = tab[(tab["model"] == r_model) & (tab["term"] == r_term)]

    if c.empty or r.empty:
        raise RuntimeError("Required rows not found in did_31_main_effects_table.csv")

    b_c = float(c["beta"].iloc[0])
    se_c = float(c["se"].iloc[0])
    b_r = float(r["beta"].iloc[0])
    se_r = float(r["se"].iloc[0])

    diff = b_c - b_r
    se_diff = float(np.sqrt(se_c ** 2 + se_r ** 2))
    z = float(diff / se_diff) if se_diff > 0 else np.nan
    pval = float(2.0 * (1.0 - norm.cdf(abs(z)))) if np.isfinite(z) else np.nan

    out = {
        "formula": "z = (beta_cancelled - beta_reinstated) / sqrt(se_cancelled^2 + se_reinstated^2)",
        "cancelled_only": {"beta": b_c, "se": se_c},
        "reinstated_only": {"beta": b_r, "se": se_r},
        "difference": diff,
        "se_difference": se_diff,
        "z_stat": z,
        "pvalue_two_sided": pval,
        "input_table": str(args.in_table),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[did_33] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
