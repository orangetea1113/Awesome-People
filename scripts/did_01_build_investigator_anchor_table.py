"""Build the investigator-level termination anchor table for the DiD study."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from project_paths import OUTPUT_DIR


GRANT_PAIRS_PATH = OUTPUT_DIR / "control_oldlogic_official_treated_grant_matches.csv"
TREATED_ROSTER_PATH = OUTPUT_DIR / "dimensions_full_treated_roster.csv"
CONTROL_ROSTER_PATH = OUTPUT_DIR / "dimensions_full_control_roster.csv"
TREATED_MAP_PATH = OUTPUT_DIR / "dimensions_full_treated_map.csv"
CONTROL_MAP_PATH = OUTPUT_DIR / "dimensions_full_control_map.csv"
ANCHOR_OUTPUT_PATH = OUTPUT_DIR / "did_investigator_anchor_table.csv"
MAP_KEEP_COLS = [
    "inv_key",
    "role",
    "agency",
    "investigator_name",
    "org_name",
    "decision",
    "matched_researcher_id",
    "final_score",
    "errors",
    "num_candidates",
    "matching_mode",
]
ROSTER_KEEP_COLS = [
    "inv_key",
    "role",
    "agency",
    "grant_id_harmonized",
    "treated_grant_key",
    "investigator_name",
    "org_name",
]
PAIR_REQUIRED_COLS = ["treated_grant_key", "control_grant_key", "treated_termination_date"]
DROP_MERGE_COLS = ["role", "agency", "investigator_name", "org_name"]

REQUIRED_INPUTS = (
    GRANT_PAIRS_PATH,
    TREATED_ROSTER_PATH,
    CONTROL_ROSTER_PATH,
    TREATED_MAP_PATH,
    CONTROL_MAP_PATH,
)


def _read_map(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for c in MAP_KEEP_COLS:
        if c not in df.columns:
            df[c] = ""
    return df[MAP_KEEP_COLS].copy()


def _read_roster(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for c in ROSTER_KEEP_COLS:
        if c not in df.columns:
            df[c] = ""
    return df[ROSTER_KEEP_COLS].copy()


def _first_termination_per_treated_grant(pairs: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PAIR_REQUIRED_COLS if c not in pairs.columns]
    if missing:
        raise ValueError(f"missing required pair columns: {missing}")
    tmp = pairs[PAIR_REQUIRED_COLS].copy()
    tmp["treated_termination_date"] = pd.to_datetime(tmp["treated_termination_date"], errors="coerce")
    tmp = tmp.sort_values(
        ["treated_grant_key", "treated_termination_date"], ascending=[True, True]
    )
    tmp = tmp.dropna(subset=["treated_termination_date"])
    tmp = tmp.drop_duplicates(subset=["treated_grant_key"], keep="first")
    return tmp


def main() -> int:
    for path in REQUIRED_INPUTS:
        if not path.exists():
            print(f"[did_01] missing input: {path}", file=sys.stderr)
            return 2

    pairs = pd.read_csv(
        GRANT_PAIRS_PATH, dtype=str, keep_default_na=False, na_values=[""]
    )
    pairs_anchor = _first_termination_per_treated_grant(pairs)
    anchor_map = dict(
        zip(pairs_anchor["treated_grant_key"], pairs_anchor["treated_termination_date"])
    )
    control_grant_map: dict[str, list[str]] = {}
    for tk, cg in zip(pairs["treated_grant_key"], pairs["control_grant_key"]):
        if not isinstance(cg, str) or not cg.strip():
            continue
        control_grant_map.setdefault(tk, [])
        if cg not in control_grant_map[tk]:
            control_grant_map[tk].append(cg)

    treated_roster = _read_roster(TREATED_ROSTER_PATH)
    control_roster = _read_roster(CONTROL_ROSTER_PATH)
    treated_map = _read_map(TREATED_MAP_PATH)
    control_map = _read_map(CONTROL_MAP_PATH)

    treated = treated_roster.merge(
        treated_map.drop(columns=DROP_MERGE_COLS),
        on="inv_key",
        how="left",
    )
    control = control_roster.merge(
        control_map.drop(columns=DROP_MERGE_COLS),
        on="inv_key",
        how="left",
    )

    treated["side"] = "treated"
    control["side"] = "control"
    treated["grant_key_inv_side"] = treated["grant_id_harmonized"]
    control["grant_key_inv_side"] = control["grant_id_harmonized"]
    treated["control_grant_key"] = treated["treated_grant_key"].map(
        lambda tk: (control_grant_map.get(tk, [""]) or [""])[0]
    )
    control["control_grant_key"] = control["grant_id_harmonized"]

    for df in (treated, control):
        df["pair_id"] = df["treated_grant_key"].astype(str) + "=>" + df["control_grant_key"].astype(str)
        df["anchor_date"] = df["treated_grant_key"].map(anchor_map)
        df["anchor_date"] = pd.to_datetime(df["anchor_date"], errors="coerce")

    combined = pd.concat([treated, control], ignore_index=True)

    combined["role_clean"] = (
        combined["role"].astype(str).str.replace("treated_", "", regex=False).str.replace("control_", "", regex=False)
    )
    combined["role_clean"] = combined["role_clean"].where(combined["role_clean"].isin(["pi", "co_pi"]), "pi")

    combined["investigator_key"] = (
        combined["side"].astype(str)
        + "|"
        + combined["pair_id"].astype(str)
        + "|"
        + combined["role_clean"].astype(str)
        + "|"
        + combined["inv_key"].astype(str)
    )

    combined["anchor_year"] = combined["anchor_date"].dt.year
    combined["anchor_month"] = combined["anchor_date"].dt.month
    combined["anchor_ym"] = combined["anchor_date"].dt.strftime("%Y-%m")

    combined["match_decision"] = combined["decision"].fillna("unmatched")
    combined["match_warning"] = combined["errors"].fillna("")
    combined["match_final_score"] = pd.to_numeric(combined["final_score"], errors="coerce")
    combined["num_candidates"] = pd.to_numeric(combined["num_candidates"], errors="coerce")

    out = combined[[
        "investigator_key",
        "side",
        "role_clean",
        "matched_researcher_id",
        "match_decision",
        "match_final_score",
        "match_warning",
        "investigator_name",
        "org_name",
        "agency",
        "treated_grant_key",
        "control_grant_key",
        "grant_key_inv_side",
        "pair_id",
        "anchor_date",
        "anchor_year",
        "anchor_month",
        "anchor_ym",
        "num_candidates",
        "matching_mode",
    ]].rename(columns={
        "role_clean": "role",
        "matched_researcher_id": "researcher_id",
    })

    out["researcher_id"] = out["researcher_id"].fillna("")
    out["anchor_date"] = out["anchor_date"].dt.strftime("%Y-%m-%d")

    out = out.drop_duplicates(subset=["investigator_key"]).reset_index(drop=True)

    out.to_csv(ANCHOR_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    total = len(out)
    treated_n = (out["side"] == "treated").sum()
    control_n = (out["side"] == "control").sum()
    matched_n = (out["researcher_id"].astype(str).str.strip() != "").sum()
    with_anchor = out["anchor_ym"].notna().sum()
    pair_ids = out["pair_id"].nunique()
    unique_rids = out.loc[out["researcher_id"] != "", "researcher_id"].nunique()

    print(
        f"[did_01] rows={total} treated={treated_n} control={control_n} "
        f"matched={matched_n} with_anchor={with_anchor} "
        f"unique_pair_ids={pair_ids} unique_researcher_ids={unique_rids} "
        f"-> {ANCHOR_OUTPUT_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
