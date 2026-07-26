"""Build PI seniority, grant-portfolio, R1, and university-rank features."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import OUTPUT_DIR


DEFAULT_ANCHOR_PATH = OUTPUT_DIR / "did_investigator_anchor_table.csv"
DEFAULT_MASTER_PATH = OUTPUT_DIR / "did_publications_enriched_master.csv"
DEFAULT_GRANTS_PATH = OUTPUT_DIR / "did_researcher_grants_lookup.csv"
DEFAULT_FEDERAL_GRANTS_PATH = (
    OUTPUT_DIR / "did_researcher_federal_grants_lookup.csv"
)
DEFAULT_USNEWS_RANKING_PATH = (
    OUTPUT_DIR / "usnews_2023_national_universities_rankings.csv"
)
DEFAULT_OUTPUT_PATH = OUTPUT_DIR / "did_pi_characteristics.csv"
DEFAULT_AUDIT_PATH = OUTPUT_DIR / "did_pi_characteristics_audit.json"
ANCHOR_REQUIRED_COLS = ["researcher_id", "side", "anchor_year", "org_name", "agency"]

JUNIOR_MAX_CAREER_AGE = 10

# Carnegie R1 ("very high research activity") institutions, normalized names.
# Minimum-viable list for an is_r1 flag; replace with an official crosswalk for
# production. Matching is done on normalized org_name (substring-aware).
R1_NAMES = {
    "harvard university", "stanford university", "massachusetts institute of technology",
    "yale university", "princeton university", "columbia university", "university of chicago",
    "university of pennsylvania", "cornell university", "duke university", "johns hopkins university",
    "northwestern university", "brown university", "vanderbilt university", "rice university",
    "university of california berkeley", "university of california los angeles",
    "university of california san diego", "university of california san francisco",
    "university of california davis", "university of california irvine",
    "university of california santa barbara", "university of california santa cruz",
    "university of california riverside", "university of california merced",
    "university of michigan", "university of michigan ann arbor", "university of washington",
    "university of wisconsin madison", "university of wisconsin", "university of texas at austin",
    "university of texas", "texas a m university", "university of north carolina at chapel hill",
    "university of north carolina", "university of minnesota", "university of illinois at urbana champaign",
    "university of illinois", "ohio state university", "pennsylvania state university",
    "michigan state university", "purdue university", "indiana university", "university of florida",
    "university of southern california", "new york university", "boston university",
    "carnegie mellon university", "georgia institute of technology", "university of maryland",
    "university of maryland college park", "university of virginia", "university of pittsburgh",
    "university of colorado boulder", "university of colorado", "university of arizona",
    "arizona state university", "university of utah", "university of iowa", "iowa state university",
    "university of georgia", "emory university", "washington university in st louis",
    "case western reserve university", "tufts university", "dartmouth college",
    "university of rochester", "university of notre dame", "georgetown university",
    "george washington university", "university of miami", "university of california",
    "rutgers the state university of new jersey", "rutgers university", "university of massachusetts",
    "university of massachusetts amherst", "stony brook university", "university at buffalo",
    "north carolina state university", "virginia commonwealth university", "virginia tech",
    "university of tennessee", "university of kentucky", "university of nebraska",
    "university of nebraska lincoln", "university of kansas", "university of oklahoma",
    "oklahoma state university", "university of missouri", "university of cincinnati",
    "university of houston", "university of texas at dallas", "university of texas at arlington",
    "university of texas health science center", "university of south florida",
    "florida state university", "university of central florida", "university of oregon",
    "oregon state university", "washington state university", "colorado state university",
    "university of new mexico", "university of hawaii", "university of hawaii at manoa",
    "louisiana state university", "university of alabama", "university of alabama at birmingham",
    "auburn university", "clemson university", "university of south carolina",
    "university of connecticut", "university of delaware", "university of vermont",
    "university of rhode island", "syracuse university", "temple university",
    "drexel university", "lehigh university", "university of illinois chicago",
    "wayne state university", "kent state university", "university of akron",
    "university of california davis", "tulane university", "university of arkansas",
    "mississippi state university", "university of mississippi", "kansas state university",
    "montana state university", "university of montana", "university of idaho",
    "university of wyoming", "university of nevada", "university of nevada reno",
    "university of nevada las vegas", "university of maryland baltimore",
    "rockefeller university", "icahn school of medicine at mount sinai", "mount sinai",
    "baylor college of medicine", "university of texas md anderson cancer center",
    "university of texas southwestern medical center", "weill cornell medicine",
}

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9 ]")

# common abbreviations in raw NIH/NSF org names -> canonical tokens
_ABBREV = {
    r"\buniv\b": "university",
    r"\bcoll\b": "college",
    r"\binst\b": "institute",
    r"\btech\b": "technology",
    r"\bsci\b": "science",
    r"\bmed\b": "medical",
    r"\bca\b": "california",
    r"\bn\b": "north",
    r"\bs\b": "south",
}
# campus / unit qualifiers that should not block a university match
_CAMPUS_TAIL = re.compile(
    r"\b(health sciences?|medical school|school of medicine|medical center|medical college|"
    r"morningside|at chicago|health system|biomedical and health sciences)\b"
)

# common org-name variants -> USNews school-name variants
_USNEWS_ALIASES = {
    "university of michigan at ann arbor": "university of michigan ann arbor",
    "university of north carolina charlotte": "university of north carolina at charlotte",
    "univ of maryland college park": "university of maryland college park",
    "university of colorado at boulder": "university of colorado boulder",
}


def _norm(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("&", " and ")
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    s = re.sub(r"^the ", "", s)
    for pat, repl in _ABBREV.items():
        s = re.sub(pat, repl, s)
    s = _WS.sub(" ", s).strip()
    return s


def _canon_for_usnews(s: str) -> str:
    n = _norm(s)
    if not n:
        return n
    n = n.replace(" university at ", " university ")
    n = n.replace(" college at ", " college ")
    n = _WS.sub(" ", n).strip()
    return _USNEWS_ALIASES.get(n, n)


def _is_r1(org_name: str) -> int:
    n = _norm(org_name)
    if not n:
        return 0
    # also test a version with campus/medical qualifiers stripped
    core = _WS.sub(" ", _CAMPUS_TAIL.sub(" ", n)).strip()
    for cand in {n, core}:
        if cand in R1_NAMES:
            return 1
        for r1 in R1_NAMES:
            if r1 in cand or cand in r1:
                return 1
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--anchor",
        type=Path,
        default=DEFAULT_ANCHOR_PATH,
        help="Required investigator anchor input.",
    )
    parser.add_argument(
        "--master",
        type=Path,
        default=DEFAULT_MASTER_PATH,
        help="Required enriched publication master input.",
    )
    parser.add_argument(
        "--grants",
        type=Path,
        default=DEFAULT_GRANTS_PATH,
        help="Optional Dimensions grant-portfolio input.",
    )
    parser.add_argument(
        "--federal-grants",
        type=Path,
        default=DEFAULT_FEDERAL_GRANTS_PATH,
        help="Optional federal grant-portfolio input.",
    )
    parser.add_argument(
        "--usnews-ranking",
        type=Path,
        default=DEFAULT_USNEWS_RANKING_PATH,
        help="Optional US News ranking input.",
    )
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_PATH)
    return parser.parse_args()


def _first_pub_year(master_path: Path) -> pd.DataFrame:
    usecols = ["researcher_id", "year"]
    rows = []
    for chunk in pd.read_csv(master_path, dtype=str, keep_default_na=False, na_values=[""], usecols=usecols, chunksize=200000):
        chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce")
        chunk = chunk.dropna(subset=["researcher_id", "year"])
        chunk = chunk[(chunk["year"] >= 1900) & (chunk["year"] <= 2100)]
        rows.append(chunk.groupby("researcher_id")["year"].min().reset_index())
    if not rows:
        return pd.DataFrame(columns=["researcher_id", "first_pub_year"])
    allmin = pd.concat(rows, ignore_index=True).groupby("researcher_id")["year"].min().reset_index()
    allmin.columns = ["researcher_id", "first_pub_year"]
    return allmin


def _parse_rank_display(s: str) -> tuple[float, float]:
    txt = (s or "").strip().lower()
    if txt == "" or txt == "unranked":
        return (np.nan, np.nan)
    nums = re.findall(r"\d+", txt)
    if not nums:
        return (np.nan, np.nan)
    if len(nums) == 1:
        v = float(int(nums[0]))
        return (v, v)
    low = float(int(nums[0]))
    high = float(int(nums[1]))
    if low > high:
        low, high = high, low
    return (low, high)


def _merge_usnews_rank(pi: pd.DataFrame, rank_path: Path) -> tuple[pd.DataFrame, dict]:
    out = pi.copy()
    out["usnews_rank_display"] = ""
    out["usnews_rank_low"] = np.nan
    out["usnews_rank_high"] = np.nan
    out["usnews_school_match"] = ""
    out["usnews_match_type"] = ""
    if not rank_path.exists():
        return out, {"ranking_file_found": False}

    rk = pd.read_csv(rank_path, dtype=str, keep_default_na=False, na_values=[""])
    if "school_name" not in rk.columns:
        return out, {"ranking_file_found": True, "ranking_file_valid": False}
    rank_display_col = None
    for candidate in ["usnews_rank_display", "usnews_2023_rank_display", "usnews_2026_rank_display"]:
        if candidate in rk.columns:
            rank_display_col = candidate
            break
    if rank_display_col is None:
        if "usnews_2023_rank" in rk.columns:
            rank_display_col = "usnews_2023_rank"
        elif "usnews_2026_rank" in rk.columns:
            rank_display_col = "usnews_2026_rank"
        else:
            rk["usnews_rank_display"] = ""
            rank_display_col = "usnews_rank_display"
    if rank_display_col != "usnews_rank_display":
        rk["usnews_rank_display"] = rk[rank_display_col].astype(str)
    rk["school_name"] = rk["school_name"].fillna("").astype(str)
    rk["rk_norm"] = rk["school_name"].map(_canon_for_usnews)
    rk = rk[rk["rk_norm"] != ""].copy()

    # keep one row per normalized school, prioritizing best (lowest) low-rank.
    parsed = rk["usnews_rank_display"].map(_parse_rank_display)
    rk["rank_low"] = [x[0] for x in parsed]
    rk["rank_high"] = [x[1] for x in parsed]
    rk["_sort_low"] = rk["rank_low"].fillna(9999)
    rk = rk.sort_values(["rk_norm", "_sort_low", "school_name"]).drop_duplicates("rk_norm", keep="first")

    exact_map = {
        r.rk_norm: (r.school_name, r.usnews_rank_display, r.rank_low, r.rank_high)
        for r in rk.itertuples(index=False)
    }
    ranked_names = list(exact_map.keys())

    out["org_norm_usnews"] = out["org_name"].map(_canon_for_usnews)

    match_school = []
    match_disp = []
    match_low = []
    match_high = []
    match_type = []

    for n in out["org_norm_usnews"].fillna("").astype(str):
        if n and n in exact_map:
            s, d, lo, hi = exact_map[n]
            match_school.append(s)
            match_disp.append(d)
            match_low.append(lo)
            match_high.append(hi)
            match_type.append("exact")
            continue

        # conservative fallback: only for likely universities/colleges
        if not any(tok in n for tok in ["university", "college", "institute", "polytechnic"]):
            match_school.append("")
            match_disp.append("")
            match_low.append(np.nan)
            match_high.append(np.nan)
            match_type.append("")
            continue

        found = None
        for rn in ranked_names:
            if rn in n or n in rn:
                found = rn
                break
        if found:
            s, d, lo, hi = exact_map[found]
            match_school.append(s)
            match_disp.append(d)
            match_low.append(lo)
            match_high.append(hi)
            match_type.append("substring")
        else:
            match_school.append("")
            match_disp.append("")
            match_low.append(np.nan)
            match_high.append(np.nan)
            match_type.append("")

    out["usnews_school_match"] = match_school
    out["usnews_rank_display"] = match_disp
    out["usnews_rank_low"] = match_low
    out["usnews_rank_high"] = match_high
    out["usnews_match_type"] = match_type
    out["is_usnews_ranked"] = np.where(out["usnews_rank_display"].astype(str).str.strip() != "", 1, 0)
    # Keep backward-compatible columns for existing downstream scripts.
    out["usnews_2023_school_match"] = out["usnews_school_match"]
    out["usnews_2023_rank_display"] = out["usnews_rank_display"]
    out["usnews_2023_rank_low"] = out["usnews_rank_low"]
    out["usnews_2023_rank_high"] = out["usnews_rank_high"]
    out["usnews_2023_match_type"] = out["usnews_match_type"]
    out["is_usnews_2023_ranked"] = out["is_usnews_ranked"]
    out["usnews_2026_school_match"] = out["usnews_school_match"]
    out["usnews_2026_rank_display"] = out["usnews_rank_display"]
    out["usnews_2026_rank_low"] = out["usnews_rank_low"]
    out["usnews_2026_rank_high"] = out["usnews_rank_high"]
    out["usnews_2026_match_type"] = out["usnews_match_type"]
    out["is_usnews_2026_ranked"] = out["is_usnews_ranked"]
    out = out.drop(columns=["org_norm_usnews"], errors="ignore")

    aud = {
        "ranking_file_found": True,
        "ranking_file_valid": True,
        "ranking_rows": int(len(rk)),
        "rank_match_count": int((out["is_usnews_ranked"] == 1).sum()),
        "rank_match_pct": round(100 * (out["is_usnews_ranked"] == 1).sum() / len(out), 2) if len(out) else 0.0,
        "rank_match_type_counts": out["usnews_match_type"].fillna("").value_counts().to_dict(),
        "rank_display_counts_top20": out.loc[
            out["usnews_rank_display"].astype(str).str.strip() != "",
            "usnews_rank_display",
        ].value_counts().head(20).to_dict(),
        "ranking_source_csv": str(rank_path),
    }
    return out, aud


def _merge_optional_grant_lookup(
    pi: pd.DataFrame,
    lookup_path: Path,
    numeric_columns: tuple[str, ...],
    merge_columns: tuple[str, ...],
    missing_columns: tuple[str, ...],
) -> pd.DataFrame:
    if not lookup_path.exists():
        for column in missing_columns:
            pi[column] = np.nan
        return pi

    grants = pd.read_csv(
        lookup_path, dtype=str, keep_default_na=False, na_values=[""]
    )
    for column in numeric_columns:
        if column in grants.columns:
            grants[column] = pd.to_numeric(grants[column], errors="coerce")
    grants = grants.drop_duplicates("researcher_id", keep="last")
    available_columns = ["researcher_id"] + [
        column for column in merge_columns if column in grants.columns
    ]
    return pi.merge(grants[available_columns], on="researcher_id", how="left")


def main() -> int:
    args = _parse_args()
    anchor = pd.read_csv(args.anchor, dtype=str, keep_default_na=False, na_values=[""])
    missing_anchor = [c for c in ANCHOR_REQUIRED_COLS if c not in anchor.columns]
    if missing_anchor:
        raise ValueError(f"anchor missing required columns: {missing_anchor}")
    anchor["researcher_id"] = anchor["researcher_id"].astype(str).str.strip()
    anchor = anchor[anchor["researcher_id"] != ""].copy()
    anchor["anchor_year"] = pd.to_numeric(anchor["anchor_year"], errors="coerce")

    # one row per researcher: prefer treated side; carry org_name, agency, anchor_year(min), side flag
    anchor["is_treated_side"] = (anchor["side"] == "treated").astype(int)
    anchor_sorted = anchor.sort_values(["researcher_id", "is_treated_side"], ascending=[True, False])
    pi = anchor_sorted.groupby("researcher_id").agg(
        org_name=("org_name", "first"),
        agency=("agency", "first"),
        ever_treated=("is_treated_side", "max"),
        anchor_year=("anchor_year", "min"),
    ).reset_index()

    fpy = _first_pub_year(args.master)
    pi = pi.merge(fpy, on="researcher_id", how="left")
    pi["career_age"] = pi["anchor_year"] - pi["first_pub_year"]
    # small negative values come from year noise (a paper dated just after the
    # anchor); clip to 0 rather than dropping, and flag larger anomalies.
    neg_mask = pi["career_age"].notna() & (pi["career_age"] < 0)
    pi.loc[neg_mask & (pi["career_age"] >= -2), "career_age"] = 0
    pi.loc[pi["career_age"].notna() & (pi["career_age"] < 0), "career_age"] = np.nan
    pi["seniority_bin"] = np.where(
        pi["career_age"].isna(), "unknown",
        np.where(pi["career_age"] < JUNIOR_MAX_CAREER_AGE, "junior", "senior"),
    )

    pi = _merge_optional_grant_lookup(
        pi,
        args.grants,
        numeric_columns=(
            "dim_grant_count_total",
            "dim_funding_usd_total",
            "dim_grants_with_funding",
            "capped_flag",
        ),
        merge_columns=(
            "dim_grant_count_total",
            "dim_funding_usd_total",
            "dim_grants_with_funding",
            "capped_flag",
        ),
        missing_columns=("dim_grant_count_total", "dim_funding_usd_total"),
    )
    pi = _merge_optional_grant_lookup(
        pi,
        args.federal_grants,
        numeric_columns=(
            "dim_federal_grant_count_total",
            "dim_federal_funding_usd_total",
            "dim_federal_grants_with_funding",
            "capped_flag",
        ),
        merge_columns=(
            "dim_federal_grant_count_total",
            "dim_federal_funding_usd_total",
            "dim_federal_grants_with_funding",
        ),
        missing_columns=(
            "dim_federal_grant_count_total",
            "dim_federal_funding_usd_total",
            "dim_federal_grants_with_funding",
        ),
    )

    pi["is_r1"] = pi["org_name"].map(_is_r1)
    pi["university_tier"] = np.where(pi["is_r1"] == 1, "R1", "other/unknown")
    pi, rank_aud = _merge_usnews_rank(pi, args.usnews_ranking)

    pi.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    n = len(pi)
    aud = {
        "researchers": int(n),
        "ever_treated": int((pi["ever_treated"] == 1).sum()),
        "first_pub_year_coverage_pct": round(100 * pi["first_pub_year"].notna().sum() / n, 2) if n else 0.0,
        "career_age_coverage_pct": round(100 * pi["career_age"].notna().sum() / n, 2) if n else 0.0,
        "seniority_bins": pi["seniority_bin"].value_counts(dropna=False).astype(int).to_dict(),
        "is_r1_count": int((pi["is_r1"] == 1).sum()),
        "is_r1_pct": round(100 * (pi["is_r1"] == 1).sum() / n, 2) if n else 0.0,
        "grant_count_coverage_pct": round(100 * pi["dim_grant_count_total"].notna().sum() / n, 2) if n else 0.0,
        "funding_coverage_pct": round(100 * pi["dim_funding_usd_total"].notna().sum() / n, 2) if n else 0.0,
        "federal_grant_count_coverage_pct": round(100 * pi["dim_federal_grant_count_total"].notna().sum() / n, 2) if n else 0.0,
        "federal_funding_coverage_pct": round(100 * pi["dim_federal_funding_usd_total"].notna().sum() / n, 2) if n else 0.0,
        "federal_funding_nonzero_count": int((pd.to_numeric(pi["dim_federal_funding_usd_total"], errors="coerce") > 0).sum()) if n else 0,
        "median_career_age": float(pi["career_age"].median()) if pi["career_age"].notna().any() else None,
        "median_dim_grant_count": float(pi["dim_grant_count_total"].median()) if pi["dim_grant_count_total"].notna().any() else None,
        "median_dim_federal_grant_count": float(pi["dim_federal_grant_count_total"].median()) if pi["dim_federal_grant_count_total"].notna().any() else None,
        "median_dim_federal_funding_usd": float(pi["dim_federal_funding_usd_total"].median()) if pi["dim_federal_funding_usd_total"].notna().any() else None,
        "note_university_tier": "is_r1 is a name-match proxy against an embedded Carnegie R1 list; replace with an official crosswalk for production.",
        "note_usnews_rank": "USNews pre-treatment ranking merged by normalized org_name -> school_name name matching (exact + conservative substring fallback).",
        "note_federal_grants": "Federal columns are keyword-based from Dimensions grant funders (not an official federal-only ontology mapping).",
        "note_grants": "grant columns reflect whatever did_08 has fetched so far; re-run after the full fetch completes.",
        "out_csv": str(args.out_csv),
    }
    aud.update(rank_aud)
    with open(args.audit, "w", encoding="utf-8") as f:
        json.dump(aud, f, indent=2, default=str)
    print(f"[did_09] wrote {args.out_csv} rows={n}")
    print(json.dumps(aud, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
