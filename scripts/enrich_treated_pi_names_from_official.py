from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests

import enrich_official_fields as off
from project_paths import INPUT_DIR, OUTPUT_DIR


RAW_NIH = INPUT_DIR / "nih_v3_terminations.csv"
RAW_NSF = INPUT_DIR / "nsf_terminations.csv"

OUT_NIH = OUTPUT_DIR / "nih_treated_official_pi_enriched.csv"
OUT_NSF = OUTPUT_DIR / "nsf_treated_official_pi_enriched.csv"
OUT_COMBINED = OUTPUT_DIR / "treated_official_pi_enriched_combined.csv"
OUT_SUMMARY = OUTPUT_DIR / "treated_official_pi_enriched_summary.json"
NIH_GRANT_COL = "grant_id"
NSF_GRANT_COL = "grant_id"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich frozen treated NIH and NSF grants with official PI fields.")
    parser.add_argument("--nih-raw", type=Path, default=RAW_NIH, help="Frozen NIH treated-grant CSV.")
    parser.add_argument("--nsf-raw", type=Path, default=RAW_NSF, help="Frozen NSF treated-grant CSV.")
    parser.add_argument("--nih-output", type=Path, default=OUT_NIH)
    parser.add_argument("--nsf-output", type=Path, default=OUT_NSF)
    parser.add_argument("--combined-output", type=Path, default=OUT_COMBINED)
    parser.add_argument("--summary-output", type=Path, default=OUT_SUMMARY)
    return parser.parse_args()


def safe(v: object) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"", "nan", "none", "nat"} else s


def first_pipe_item(v: object) -> str:
    s = safe(v)
    if not s:
        return ""
    for part in s.split("|"):
        p = safe(part)
        if p:
            return p
    return ""


def col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([""] * len(df), index=df.index, dtype="object")


def nsf_primary_name(row: pd.Series) -> str:
    direct = safe(row.get("nsf_pd_pi_name_official"))
    if direct:
        return direct
    first = safe(row.get("nsf_pi_first_name_official"))
    last = safe(row.get("nsf_pi_last_name_official"))
    full = " ".join([x for x in [first, last] if x]).strip()
    return full


def enrich_nih_raw() -> pd.DataFrame:
    raw = pd.read_csv(RAW_NIH, dtype=str, low_memory=False)
    if NIH_GRANT_COL not in raw.columns:
        raise ValueError(f"missing required NIH column: {NIH_GRANT_COL}")
    raw["grant_id_harmonized"] = raw[NIH_GRANT_COL].fillna("").astype(str).str.strip()
    raw = raw[raw["grant_id_harmonized"] != ""].copy()

    off.NIH_RAW = RAW_NIH
    session = requests.Session()
    ids = raw["grant_id_harmonized"].drop_duplicates().tolist()

    en = off.enrich_nih(ids, session=session)
    if not en.empty:
        en = off.enrich_nih_retry_missing(session, en)

    ok = en["nih_fetch_status"].fillna("").astype(str).str.startswith("ok") if not en.empty else pd.Series(dtype=bool)
    missing_ids = (
        en.loc[~ok, "grant_id_harmonized"].dropna().astype(str).str.strip().tolist() if not en.empty else []
    )
    if missing_ids:
        fb = off.enrich_nih_by_appl_ids(missing_ids)
        if not fb.empty:
            en = en.merge(fb, on="grant_id_harmonized", how="left")
            mask = ~en["nih_fetch_status"].fillna("").astype(str).str.startswith("ok")
            fill_pairs = [
                ("nih_contact_pi_name", "nih_contact_pi_name_fb"),
                ("nih_pi_primary_names", "nih_pi_primary_names_fb"),
                ("nih_co_pi_names", "nih_co_pi_names_fb"),
                ("nih_org_name_official", "nih_org_name_official_fb"),
                ("nih_org_city_official", "nih_org_city_official_fb"),
                ("nih_org_state_official", "nih_org_state_official_fb"),
                ("nih_org_country_official", "nih_org_country_official_fb"),
                ("nih_project_detail_url", "nih_project_detail_url_fb"),
            ]
            for dst, src in fill_pairs:
                if dst not in en.columns:
                    en[dst] = ""
                if src in en.columns:
                    dst_empty = en[dst].fillna("").astype(str).str.strip().eq("")
                    src_nonempty = en[src].fillna("").astype(str).str.strip().ne("")
                    mfill = mask & dst_empty & src_nonempty
                    en.loc[mfill, dst] = en.loc[mfill, src]
            if "nih_fetch_status_fb" in en.columns:
                ok_fb = mask & en["nih_fetch_status_fb"].fillna("").eq("ok")
                en.loc[ok_fb, "nih_fetch_status"] = "ok_fallback_appl_id"

    out = raw.merge(en, on="grant_id_harmonized", how="left")
    out["agency"] = "NIH"
    out["pi_name_final"] = col(out, "nih_contact_pi_name").map(safe)
    out["pi_name_final"] = pd.Series(out["pi_name_final"]).where(
        pd.Series(out["pi_name_final"]).astype(str).str.strip() != "",
        col(out, "nih_pi_primary_names").map(first_pipe_item),
    )
    out["pi_name_final"] = pd.Series(out["pi_name_final"]).where(
        pd.Series(out["pi_name_final"]).astype(str).str.strip() != "",
        col(out, "nih_co_pi_names").map(first_pipe_item),
    )
    out["pi_name_source"] = ""
    out.loc[col(out, "nih_contact_pi_name").fillna("").astype(str).str.strip() != "", "pi_name_source"] = "nih_contact_pi_name"
    m_primary = (
        out["pi_name_source"].eq("")
        & col(out, "nih_pi_primary_names").fillna("").astype(str).str.strip().ne("")
    )
    out.loc[m_primary, "pi_name_source"] = "nih_pi_primary_names"
    m_co = (
        out["pi_name_source"].eq("")
        & col(out, "nih_co_pi_names").fillna("").astype(str).str.strip().ne("")
    )
    out.loc[m_co, "pi_name_source"] = "nih_co_pi_names"
    out["pi_org_name_final"] = col(out, "nih_org_name_official").map(safe)
    out["project_title_final"] = col(out, "title").map(safe)
    return out


def enrich_nsf_raw() -> pd.DataFrame:
    raw = pd.read_csv(RAW_NSF, dtype=str, low_memory=False)
    if NSF_GRANT_COL not in raw.columns:
        raise ValueError(f"missing required NSF column: {NSF_GRANT_COL}")
    raw["grant_id_harmonized"] = raw[NSF_GRANT_COL].fillna("").astype(str).str.strip()
    raw = raw[raw["grant_id_harmonized"] != ""].copy()

    session = requests.Session()
    ids = raw["grant_id_harmonized"].drop_duplicates().tolist()
    en = off.enrich_nsf(ids, session=session)
    if not en.empty:
        en = off.enrich_nsf_retry_missing(session, en)

    out = raw.merge(en, on="grant_id_harmonized", how="left")
    out["agency"] = "NSF"
    out["pi_name_final"] = out.apply(nsf_primary_name, axis=1)
    out["pi_name_source"] = ""
    out.loc[col(out, "nsf_pd_pi_name_official").fillna("").astype(str).str.strip() != "", "pi_name_source"] = "nsf_pd_pi_name_official"
    m_split = (
        out["pi_name_source"].eq("")
        & (
            col(out, "nsf_pi_first_name_official").fillna("").astype(str).str.strip().ne("")
            | col(out, "nsf_pi_last_name_official").fillna("").astype(str).str.strip().ne("")
        )
    )
    out.loc[m_split, "pi_name_source"] = "nsf_pi_first_last_official"
    out["pi_org_name_final"] = col(out, "nsf_awardee_name_official").map(safe)
    out["pi_org_name_final"] = pd.Series(out["pi_org_name_final"]).where(
        pd.Series(out["pi_org_name_final"]).astype(str).str.strip() != "",
        col(out, "org_name").map(safe),
    )
    out["project_title_final"] = col(out, "nsf_title_official").map(safe)
    out["project_title_final"] = pd.Series(out["project_title_final"]).where(
        pd.Series(out["project_title_final"]).astype(str).str.strip() != "",
        col(out, "project_title").map(safe),
    )
    return out


def main() -> None:
    global RAW_NIH, RAW_NSF, OUT_NIH, OUT_NSF, OUT_COMBINED, OUT_SUMMARY
    args = parse_args()
    RAW_NIH = args.nih_raw
    RAW_NSF = args.nsf_raw
    OUT_NIH = args.nih_output
    OUT_NSF = args.nsf_output
    OUT_COMBINED = args.combined_output
    OUT_SUMMARY = args.summary_output

    nih = enrich_nih_raw()
    nsf = enrich_nsf_raw()

    nih.to_csv(OUT_NIH, index=False, encoding="utf-8-sig")
    nsf.to_csv(OUT_NSF, index=False, encoding="utf-8-sig")

    common_cols = sorted(set(nih.columns) | set(nsf.columns))
    nih2 = nih.reindex(columns=common_cols)
    nsf2 = nsf.reindex(columns=common_cols)
    combined = pd.concat([nih2, nsf2], ignore_index=True)
    combined.to_csv(OUT_COMBINED, index=False, encoding="utf-8-sig")

    summary = {
        "inputs": {
            "nih_raw": str(RAW_NIH),
            "nsf_raw": str(RAW_NSF),
        },
        "nih": {
            "rows": int(len(nih)),
            "with_pi_name_final": int(nih["pi_name_final"].fillna("").astype(str).str.strip().ne("").sum()),
            "with_org_final": int(nih["pi_org_name_final"].fillna("").astype(str).str.strip().ne("").sum()),
            "fetch_status": col(nih, "nih_fetch_status").fillna("missing").value_counts().to_dict(),
        },
        "nsf": {
            "rows": int(len(nsf)),
            "with_pi_name_final": int(nsf["pi_name_final"].fillna("").astype(str).str.strip().ne("").sum()),
            "with_org_final": int(nsf["pi_org_name_final"].fillna("").astype(str).str.strip().ne("").sum()),
            "fetch_status": col(nsf, "nsf_fetch_status").fillna("missing").value_counts().to_dict(),
        },
        "combined_rows": int(len(combined)),
        "outputs": {
            "nih": str(OUT_NIH),
            "nsf": str(OUT_NSF),
            "combined": str(OUT_COMBINED),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
