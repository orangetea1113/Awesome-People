"""Shared July DiD group, panel, and regression helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AMBIGUOUS_TO_REINSTATED_STATUSES = {
    "unfrozen (confirmed)",
    "renewed after delay",
    "unfrozen",
}


def assign_july_group(cancel_type: str, detailed_status: str) -> str:
    """Map strict fields to v3 groups by final funding status.

    v3 rule:
    - Reinstated: freeze-only unfrozen OR cancelled-then-reinstated.
    - Cancelled: permanently cancelled (not restored).
    - Still Frozen: unresolved frozen cases (excluded from main analyses).
    """
    cancel_type = str(cancel_type or "").strip().lower()
    detailed_status = str(detailed_status or "").strip().lower()

    if cancel_type == "cancelled_permanent_strict":
        return "Cancelled"

    if cancel_type == "cancelled_reinstated_strict":
        return "Reinstated"

    if detailed_status == "frozen":
        return "Still Frozen"

    if (
        cancel_type == "ambiguous_or_other"
        and detailed_status in AMBIGUOUS_TO_REINSTATED_STATUSES
    ):
        return "Reinstated"

    return "Other/Unknown"


def read_group_classification(path: Path) -> pd.DataFrame:
    """Read strict grant classifications and add the July group."""
    strict = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    strict["grant_id_harmonized"] = strict["grant_id_harmonized"].astype(str).str.strip()
    strict["group"] = strict.apply(
        lambda row: assign_july_group(
            row.get("cancel_type_strict", ""),
            row.get("detailed_status", ""),
        ),
        axis=1,
    )
    return strict


def read_pair_groups(anchor_path: Path, strict_path: Path) -> pd.DataFrame:
    """Match each treated pair to its July cancellation group."""
    strict = read_group_classification(strict_path)
    anchor = pd.read_csv(anchor_path, dtype=str, keep_default_na=False, na_values=[""])
    treated = anchor[anchor["side"].astype(str).str.lower().eq("treated")].copy()
    treated["treated_grant_key"] = treated["treated_grant_key"].astype(str).str.strip()
    pairs = (
        treated[["pair_id", "treated_grant_key"]]
        .dropna()
        .drop_duplicates("pair_id")
        .merge(
            strict[["grant_id_harmonized", "group"]].drop_duplicates("grant_id_harmonized"),
            left_on="treated_grant_key",
            right_on="grant_id_harmonized",
            how="left",
        )
    )
    pairs["group"] = pairs["group"].fillna("Other/Unknown")
    return pairs


def read_observable_panel(path: Path, numeric_columns: list[str]) -> pd.DataFrame:
    """Read a July panel, coerce numeric fields, and keep observable rows."""
    panel = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for column in numeric_columns:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    return panel[panel["observable_flag"] == 1].copy()


def format_regression_result(
    result: object,
    labels: dict[str, object],
    term: str,
) -> dict[str, object]:
    """Return one regression result row in the established CSV schema."""
    confidence_interval = result.confint()
    return {
        **labels,
        "term": term,
        "beta": float(result.coef().get(term, np.nan)),
        "se": float(result.se().get(term, np.nan)),
        "pval": float(result.pvalue().get(term, np.nan)),
        "ci_lo": (
            float(confidence_interval.loc[term].iloc[0])
            if term in confidence_interval.index
            else np.nan
        ),
        "ci_hi": (
            float(confidence_interval.loc[term].iloc[1])
            if term in confidence_interval.index
            else np.nan
        ),
        "n_obs": int(result._N),
    }


def manual_wald_equality_test(result: object, term1: str, term2: str) -> dict[str, object]:
    """Apply the existing manual one-degree-of-freedom Wald formula."""
    from scipy.stats import chi2

    coefficients = result.coef()
    coefficient_names = list(coefficients.index)
    if term1 not in coefficient_names or term2 not in coefficient_names:
        return {"term1": term1, "term2": term2, "error": "terms not found"}

    difference = float(coefficients[term1] - coefficients[term2])
    covariance = np.asarray(result._vcov)
    index1 = coefficient_names.index(term1)
    index2 = coefficient_names.index(term2)
    variance = float(
        covariance[index1, index1]
        + covariance[index2, index2]
        - 2.0 * covariance[index1, index2]
    )
    if variance <= 0:
        return {
            "term1": term1,
            "term2": term2,
            "error": f"non-positive variance: {variance}",
        }

    statistic = (difference * difference) / variance
    return {
        "term1": term1,
        "term2": term2,
        "difference": difference,
        "statistic": float(statistic),
        "pvalue": float(1.0 - chi2.cdf(statistic, df=1)),
        "df": 1,
    }
