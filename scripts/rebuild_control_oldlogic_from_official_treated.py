from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from grant_pipeline.nih_similar import fetch_similar_projects, flatten_payload_rows, make_context_from_row
from grant_pipeline.nsf_api import derive_program_anchor, flatten_award_rows, query_nsf_awards
from grant_pipeline.normalize import clean_text_basic
from project_paths import OUTPUT_DIR


IN_COMBINED = OUTPUT_DIR / "treated_official_pi_enriched_combined.csv"
OUT_DIR = OUTPUT_DIR
OUT_TREATED_NIH = OUT_DIR / "treated_official_nih_for_controls.csv"
OUT_TREATED_NSF = OUT_DIR / "treated_official_nsf_for_controls.csv"
OUT_NIH_RAW = OUT_DIR / "nih_control_candidates_raw_official_treated.csv"
OUT_NSF_RAW = OUT_DIR / "nsf_control_candidates_raw_official_treated.csv"
OUT_NIH_CLEAN = OUT_DIR / "nih_control_candidates_clean_official_treated.csv"
OUT_NSF_CLEAN = OUT_DIR / "nsf_control_candidates_clean_official_treated.csv"
OUT_GRANT = OUT_DIR / "control_oldlogic_official_treated_grant_matches.csv"
OUT_PI = OUT_DIR / "control_oldlogic_official_treated_pi_level.csv"
OUT_SUMMARY = OUT_DIR / "control_oldlogic_official_treated_summary.json"
TREATED_REQUIRED_COLS = ["agency", "grant_id_harmonized"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build canonical old-logic NIH/NSF controls from officially enriched treated grants."
    )
    parser.add_argument("--input", type=Path, default=IN_COMBINED, help="Officially enriched treated-grant CSV.")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Directory for all control outputs.")
    return parser.parse_args()


def configure_paths(input_path: Path, output_dir: Path) -> None:
    global IN_COMBINED, OUT_DIR, OUT_TREATED_NIH, OUT_TREATED_NSF
    global OUT_NIH_RAW, OUT_NSF_RAW, OUT_NIH_CLEAN, OUT_NSF_CLEAN
    global OUT_GRANT, OUT_PI, OUT_SUMMARY
    IN_COMBINED = input_path
    OUT_DIR = output_dir
    OUT_TREATED_NIH = OUT_DIR / "treated_official_nih_for_controls.csv"
    OUT_TREATED_NSF = OUT_DIR / "treated_official_nsf_for_controls.csv"
    OUT_NIH_RAW = OUT_DIR / "nih_control_candidates_raw_official_treated.csv"
    OUT_NSF_RAW = OUT_DIR / "nsf_control_candidates_raw_official_treated.csv"
    OUT_NIH_CLEAN = OUT_DIR / "nih_control_candidates_clean_official_treated.csv"
    OUT_NSF_CLEAN = OUT_DIR / "nsf_control_candidates_clean_official_treated.csv"
    OUT_GRANT = OUT_DIR / "control_oldlogic_official_treated_grant_matches.csv"
    OUT_PI = OUT_DIR / "control_oldlogic_official_treated_pi_level.csv"
    OUT_SUMMARY = OUT_DIR / "control_oldlogic_official_treated_summary.json"


def safe(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"", "nan", "none", "nat"} else s


def parse_year(value: object) -> int | None:
    text = safe(value)
    if not text:
        return None
    m = re.search(r"(19|20)\d{2}", text)
    return int(m.group(0)) if m else None


def split_semicolon_names(raw: object) -> list[str]:
    s = safe(raw)
    if not s:
        return []
    parts = [p.strip(" ;,") for p in s.split(";")]
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if not p:
            continue
        k = p.upper()
        if k in seen:
            continue
        seen.add(k)
        out.append(p)
    return out


def col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([""] * len(df), index=df.index, dtype="object")


def chunk_df(df: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    return [df.iloc[i : i + n].copy() for i in range(0, len(df), n)]


def prepare_treated_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(IN_COMBINED, dtype=str, low_memory=False)
    missing_required = [c for c in TREATED_REQUIRED_COLS if c not in df.columns]
    if missing_required:
        raise ValueError(f"treated combined input missing required columns: {missing_required}")
    df["agency"] = df["agency"].map(safe)
    df["grant_id_harmonized"] = col(df, "grant_id_harmonized").map(safe)

    nih = df[df["agency"] == "NIH"].copy()
    nih["grant_key"] = nih["grant_id_harmonized"]
    nih["pi_name"] = col(nih, "pi_name_final").map(safe)
    nih["pi_org_name"] = col(nih, "pi_org_name_final").map(safe)
    nih["project_title"] = col(nih, "project_title_final").map(safe)
    nih["termination_date"] = col(nih, "latest_termination_date").map(safe)
    nih["termination_date"] = nih["termination_date"].where(
        nih["termination_date"].str.strip() != "",
        col(nih, "frozen_date").map(safe),
    )
    nih["termination_date"] = nih["termination_date"].where(
        nih["termination_date"].str.strip() != "",
        col(nih, "project_end").map(safe),
    )
    nih["reporter_url"] = col(nih, "reporter_url").map(safe)
    nih["appl_id"] = col(nih, "nih_appl_id").map(safe)
    nih["core_project_num"] = col(nih, "core_award_number").map(safe)
    nih["full_project_num"] = col(nih, "full_award_number").map(safe)
    nih = nih[
        [
            "grant_key",
            "project_title",
            "pi_name",
            "pi_org_name",
            "termination_date",
            "reporter_url",
            "appl_id",
            "core_project_num",
            "full_project_num",
            "activity_code",
            "project_start",
            "project_end",
        ]
    ].drop_duplicates("grant_key", keep="first")

    nsf = df[df["agency"] == "NSF"].copy()
    nsf["grant_key"] = nsf["grant_id_harmonized"]
    nsf["pi_name"] = col(nsf, "pi_name_final").map(safe)
    nsf["pi_org_name"] = col(nsf, "pi_org_name_final").map(safe)
    nsf["project_title"] = col(nsf, "project_title_final").map(safe)
    nsf["termination_date"] = col(nsf, "termination_date").map(safe)
    nsf["start_year"] = pd.to_datetime(col(nsf, "nsf_start_date"), errors="coerce").dt.year
    nsf = nsf[
        [
            "grant_key",
            "project_title",
            "pi_name",
            "pi_org_name",
            "termination_date",
            "nsf_program_name",
            "nsf_primary_program",
            "start_year",
            "nsf_start_date",
            "nsf_end_date",
        ]
    ].drop_duplicates("grant_key", keep="first")

    nih.to_csv(OUT_TREATED_NIH, index=False, encoding="utf-8-sig")
    nsf.to_csv(OUT_TREATED_NSF, index=False, encoding="utf-8-sig")
    return nih, nsf


def fetch_nih_raw(nih: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
    all_rows: list[dict[str, object]] = []
    logs: list[dict[str, object]] = []

    def process_row(row: pd.Series) -> tuple[list[dict[str, object]], dict[str, object]]:
        context = make_context_from_row(row.to_dict())
        session = requests.Session()
        status, payload, error_detail = fetch_similar_projects(
            context=context,
            session=session,
            endpoint_url="https://reporter.nih.gov/services/Projects/SimilarProjects",
            timeout_seconds=30,
        )
        flattened = flatten_payload_rows(context, payload)
        log_row = {
            "treated_grant_key": context.treated_grant_key,
            "treated_project_id": context.treated_project_id,
            "status": status,
            "error_detail": error_detail,
            "n_flattened_rows": len(flattened),
        }
        return flattened, log_row

    completed = 0
    total = len(nih)
    for batch_idx, batch in enumerate(chunk_df(nih, 50), start=1):
        futures = []
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
            for _, row in batch.iterrows():
                futures.append(executor.submit(process_row, row))
            for future in as_completed(futures):
                flattened, log_row = future.result()
                all_rows.extend(flattened)
                logs.append(log_row)
                completed += 1
        pd.DataFrame(all_rows).to_csv(OUT_NIH_RAW, index=False, encoding="utf-8-sig")
        print(
            f"NIH fetch batch {batch_idx}: completed {completed}/{total}, raw_rows={len(all_rows)}",
            flush=True,
        )

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(OUT_NIH_RAW, index=False, encoding="utf-8-sig")
    return raw_df


def derive_similar_grant_key(df: pd.DataFrame) -> pd.Series:
    key = col(df, "similar_core_project_num").fillna("")
    key = key.where(key.astype(str).str.strip() != "", col(df, "similar_full_project_num"))
    key = key.where(key.astype(str).str.strip() != "", col(df, "similar_project_appl_id"))
    return key.astype("string").str.strip()


def is_active_row(is_active: str, project_status: str) -> bool:
    active_text = safe(is_active).upper()
    status_text = safe(project_status).upper()
    if active_text in {"TRUE", "1", "Y", "YES", "ACTIVE"}:
        return True
    if status_text and any(token in status_text for token in ["TERMINATED", "CLOSED", "INACTIVE", "ENDED"]):
        return False
    if status_text and any(token in status_text for token in ["ACTIVE", "ONGOING"]):
        return True
    return False


def parse_pi_name(raw_pi: object, raw_item_json: object) -> str:
    if isinstance(raw_pi, str) and raw_pi.strip():
        return clean_text_basic(raw_pi)
    if isinstance(raw_item_json, str) and raw_item_json.strip():
        try:
            obj = json.loads(raw_item_json)
        except ValueError:
            return ""
        pi_info = obj.get("pi_info")
        if isinstance(pi_info, list):
            names = []
            for pi in pi_info:
                if isinstance(pi, dict):
                    name = pi.get("pi_name") or pi.get("name")
                    if name:
                        names.append(str(name).strip())
                elif isinstance(pi, str) and pi.strip():
                    names.append(pi.strip())
            return "; ".join(names)
        if isinstance(pi_info, dict):
            name = pi_info.get("pi_name") or pi_info.get("name")
            if name:
                return str(name).strip()
        if isinstance(pi_info, str):
            return pi_info.strip()
    return ""


def clean_nih_candidates(raw_df: pd.DataFrame, nih_treated: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    similar = raw_df.copy()
    if similar.empty:
        clean = pd.DataFrame()
        best = pd.DataFrame()
        clean.to_csv(OUT_NIH_CLEAN, index=False, encoding="utf-8-sig")
        return clean, best

    treated_keys = set(nih_treated["grant_key"].dropna().astype(str).str.strip())
    treated_appl_ids = set(col(nih_treated, "appl_id").dropna().astype(str).str.strip())
    treated_core = set(col(nih_treated, "core_project_num").dropna().astype(str).str.strip())
    treated_full = set(col(nih_treated, "full_project_num").dropna().astype(str).str.strip())

    similar["grant_key"] = derive_similar_grant_key(similar)
    similar["project_title"] = col(similar, "similar_project_title").map(clean_text_basic)
    similar["pi_name"] = [
        parse_pi_name(pi, raw_json)
        for pi, raw_json in zip(col(similar, "similar_pi_info"), col(similar, "raw_item_json"))
    ]
    similar["pi_name"] = pd.Series(similar["pi_name"]).map(clean_text_basic)
    similar["pi_org_name"] = col(similar, "similar_org_name").map(clean_text_basic)
    similar["similar_project_id"] = col(similar, "similar_project_appl_id")
    similar["match_score_num"] = pd.to_numeric(col(similar, "match_score"), errors="coerce")
    similar["rank_num"] = pd.to_numeric(col(similar, "rank"), errors="coerce")
    similar = similar.sort_values(
        by=["treated_grant_key", "grant_key", "match_score_num", "rank_num"],
        ascending=[True, True, False, True],
        na_position="last",
    ).drop_duplicates(subset=["treated_grant_key", "grant_key"], keep="first")

    reasons = []
    flags = []
    for _, row in similar.iterrows():
        row_reasons = []
        eligible = True
        row_key = safe(row.get("grant_key"))
        treated_key = safe(row.get("treated_grant_key"))

        if not row_key:
            eligible = False
            row_reasons.append("missing_control_grant_key")
        if row_key and row_key in treated_keys:
            eligible = False
            row_reasons.append("control_is_terminated_treated_key")
        if row_key and row_key in treated_appl_ids:
            eligible = False
            row_reasons.append("control_is_terminated_appl_id")
        if row_key and row_key in treated_core:
            eligible = False
            row_reasons.append("control_is_terminated_core_num")
        if row_key and row_key in treated_full:
            eligible = False
            row_reasons.append("control_is_terminated_full_num")
        if row_key and treated_key and row_key == treated_key:
            eligible = False
            row_reasons.append("self_match")
        if not safe(row.get("pi_name")):
            eligible = False
            row_reasons.append("missing_pi")
        if not safe(row.get("pi_org_name")):
            eligible = False
            row_reasons.append("missing_org")
        if not is_active_row(safe(row.get("is_active")), safe(row.get("project_status"))):
            eligible = False
            row_reasons.append("not_active_or_unknown_status")

        flags.append("eligible" if eligible else "ineligible")
        reasons.append(";".join(row_reasons) if row_reasons else "passed_all_rules")

    similar["eligibility_flag"] = flags
    similar["eligibility_reason"] = reasons

    out_cols = [
        "treated_grant_key",
        "treated_project_id",
        "treated_termination_date",
        "treated_pi_name",
        "treated_pi_org_name",
        "similar_project_id",
        "grant_key",
        "project_title",
        "pi_name",
        "pi_org_name",
        "activity_code",
        "admin_ic",
        "fiscal_year",
        "is_active",
        "match_score",
        "rank",
        "source",
        "eligibility_flag",
        "eligibility_reason",
    ]
    for c in out_cols:
        if c not in similar.columns:
            similar[c] = pd.NA
    clean = similar[out_cols].copy()
    clean["agency"] = "NIH"
    clean.to_csv(OUT_NIH_CLEAN, index=False, encoding="utf-8-sig")

    eligible = clean[clean["eligibility_flag"] == "eligible"].copy()
    eligible["treated_year_num"] = eligible["treated_termination_date"].map(parse_year)
    eligible["candidate_year_num"] = pd.to_numeric(eligible["fiscal_year"], errors="coerce")
    eligible["year_gap"] = (eligible["candidate_year_num"] - eligible["treated_year_num"]).abs()
    eligible["year_gap"] = eligible["year_gap"].fillna(9999)
    best = (
        eligible.sort_values(
            by=["treated_grant_key", "year_gap", "match_score", "rank"],
            ascending=[True, True, False, True],
            na_position="last",
        )
        .drop_duplicates(subset=["treated_grant_key"], keep="first")
        .copy()
    )
    return clean, best


def fetch_nsf_raw(nsf_treated: pd.DataFrame, max_workers: int = 10) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def process_row(row: pd.Series) -> list[dict[str, object]]:
        anchor = derive_program_anchor(row.to_dict())
        session = requests.Session()
        status, payload, error = query_nsf_awards(session, anchor, timeout_seconds=20)
        flat = flatten_award_rows(anchor, payload)
        if not flat:
            return [
                {
                    "agency": "NSF",
                    "treated_grant_key": anchor.treated_grant_key,
                    "treated_termination_date": anchor.treated_termination_date,
                    "treated_program_label": anchor.treated_program_label,
                    "treated_start_year": anchor.treated_start_year,
                    "treated_pi_name": anchor.treated_pi_name,
                    "treated_pi_org_name": anchor.treated_pi_org_name,
                    "grant_key": "",
                    "project_title": "",
                    "pi_name": "",
                    "pi_last_name": "",
                    "pi_org_name": "",
                    "program_label": "",
                    "program_element": "",
                    "award_start_date": "",
                    "award_end_date": "",
                    "funds_obligated_amt": "",
                    "date": "",
                    "estimated_total_amt": "",
                    "awardee_city": "",
                    "awardee_state_code": "",
                    "source": "nsf_official_api",
                    "fetch_status": status,
                    "fetch_error": error,
                }
            ]
        for r in flat:
            r["fetch_status"] = status
            r["fetch_error"] = error
        return flat

    completed = 0
    total = len(nsf_treated)
    for batch_idx, batch in enumerate(chunk_df(nsf_treated, 50), start=1):
        futures = []
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
            for _, row in batch.iterrows():
                futures.append(executor.submit(process_row, row))
            for future in as_completed(futures):
                flat = future.result()
                rows.extend(flat)
                completed += 1
        pd.DataFrame(rows).to_csv(OUT_NSF_RAW, index=False, encoding="utf-8-sig")
        print(
            f"NSF fetch batch {batch_idx}: completed {completed}/{total}, raw_rows={len(rows)}",
            flush=True,
        )

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(OUT_NSF_RAW, index=False, encoding="utf-8-sig")
    return raw_df


def related_program(treated_program: str, candidate_program: str) -> bool:
    t = clean_text_basic(treated_program).upper()
    c = clean_text_basic(candidate_program).upper()
    if not t or not c:
        return False
    if t == c:
        return True
    t_tokens = set(t.replace(";", " ").split())
    c_tokens = set(c.replace(";", " ").split())
    overlap = len(t_tokens & c_tokens)
    return overlap >= 3


def is_active_nonterminated(row: pd.Series) -> bool:
    end_date = safe(row.get("award_end_date"))
    return bool(end_date or safe(row.get("grant_key")))


def clean_nsf_candidates(raw_df: pd.DataFrame, nsf_treated: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_candidates = raw_df.copy()
    if raw_candidates.empty:
        clean = pd.DataFrame()
        best = pd.DataFrame()
        clean.to_csv(OUT_NSF_CLEAN, index=False, encoding="utf-8-sig")
        return clean, best

    treated_keys = set(nsf_treated["grant_key"].dropna().astype(str).str.strip())

    flags = []
    reasons = []
    for _, row in raw_candidates.iterrows():
        eligible = True
        row_reasons = []
        grant_key = safe(row.get("grant_key"))

        if not grant_key:
            eligible = False
            row_reasons.append("missing_grant_key")
        if grant_key in treated_keys:
            eligible = False
            row_reasons.append("grant_in_terminated_set")
        if safe(row.get("treated_grant_key")) == grant_key:
            eligible = False
            row_reasons.append("self_match")
        if not related_program(safe(row.get("treated_program_label")), safe(row.get("program_label"))):
            eligible = False
            row_reasons.append("program_not_same_or_related")
        if not safe(row.get("pi_org_name")):
            eligible = False
            row_reasons.append("missing_org")
        if not safe(row.get("project_title")):
            eligible = False
            row_reasons.append("missing_project_title")
        if not is_active_nonterminated(row):
            eligible = False
            row_reasons.append("not_active_or_undetermined")

        flags.append("eligible" if eligible else "ineligible")
        reasons.append(";".join(row_reasons) if row_reasons else "passed_all_rules")

    raw_candidates["eligibility_flag"] = flags
    raw_candidates["eligibility_reason"] = reasons
    raw_candidates["program_year"] = pd.to_datetime(raw_candidates["award_start_date"], errors="coerce").dt.year

    ordered_cols = [
        "agency",
        "treated_grant_key",
        "treated_termination_date",
        "treated_program_label",
        "treated_start_year",
        "treated_pi_name",
        "treated_pi_org_name",
        "grant_key",
        "project_title",
        "pi_name",
        "pi_org_name",
        "program_label",
        "program_year",
        "award_start_date",
        "award_end_date",
        "eligibility_flag",
        "eligibility_reason",
        "source",
    ]
    for c in ordered_cols:
        if c not in raw_candidates.columns:
            raw_candidates[c] = pd.NA
    clean = raw_candidates[ordered_cols].copy()
    clean.to_csv(OUT_NSF_CLEAN, index=False, encoding="utf-8-sig")

    pi_rows = clean[clean["eligibility_flag"] == "eligible"].copy()
    pi_rows["treated_year_num"] = pi_rows["treated_termination_date"].map(parse_year)
    pi_rows["candidate_year_num"] = pd.to_numeric(pi_rows["program_year"], errors="coerce")
    pi_rows["year_gap"] = (pi_rows["candidate_year_num"] - pi_rows["treated_year_num"]).abs()
    pi_rows["year_gap"] = pi_rows["year_gap"].fillna(9999)
    best = (
        pi_rows.sort_values(
            by=["treated_grant_key", "year_gap", "program_year"],
            ascending=[True, True, False],
            na_position="last",
        )
        .drop_duplicates(subset=["treated_grant_key"], keep="first")
        .copy()
    )
    return clean, best


def build_outputs(nih_best: pd.DataFrame, nsf_best: pd.DataFrame, nih_treated: pd.DataFrame, nsf_treated: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    treated = pd.concat(
        [
            nih_treated.assign(agency="NIH"),
            nsf_treated.assign(agency="NSF"),
        ],
        ignore_index=True,
    )
    treated = treated.rename(
        columns={
            "grant_key": "treated_grant_key",
            "project_title": "treated_project_title",
            "pi_name": "treated_pi_name_raw",
            "pi_org_name": "treated_org_name",
            "termination_date": "treated_termination_date",
            "nsf_program_name": "treated_nsf_program_name",
            "nsf_primary_program": "treated_nsf_primary_program",
        }
    )

    nih_g = nih_best.copy()
    if not nih_g.empty:
        nih_g = nih_g.rename(
            columns={
                "grant_key": "control_grant_key",
                "project_title": "control_project_title",
                "pi_name": "control_pi_name_raw",
                "pi_org_name": "control_org_name",
                "activity_code": "control_program_label",
                "fiscal_year": "control_program_year",
                "match_score": "selection_score",
                "rank": "selection_rank",
                "source": "control_source",
            }
        )
        nih_g["agency"] = "NIH"
        nih_g["selection_rule"] = "nih_old_rule_best_by_yeargap_then_matchscore_then_rank"
    nsf_g = nsf_best.copy()
    if not nsf_g.empty:
        nsf_g = nsf_g.rename(
            columns={
                "grant_key": "control_grant_key",
                "project_title": "control_project_title",
                "pi_name": "control_pi_name_raw",
                "pi_org_name": "control_org_name",
                "program_label": "control_program_label",
                "program_year": "control_program_year",
                "source": "control_source",
            }
        )
        nsf_g["agency"] = "NSF"
        nsf_g["selection_rule"] = "nsf_old_rule_best_by_same_program_then_yeargap_then_program_year"
        nsf_g["selection_score"] = pd.NA
        nsf_g["selection_rank"] = pd.NA

    grant_df = pd.concat([nih_g, nsf_g], ignore_index=True, sort=False)
    grant_df = grant_df.merge(
        treated[
            [
                "agency",
                "treated_grant_key",
                "treated_project_title",
                "treated_pi_name_raw",
                "treated_org_name",
                "treated_termination_date",
                "treated_nsf_program_name",
                "treated_nsf_primary_program",
            ]
        ],
        on=["agency", "treated_grant_key"],
        how="left",
        suffixes=("", "_treated"),
    )
    grant_df["treated_match_id"] = grant_df["treated_grant_key"]
    keep = [
        "agency",
        "treated_match_id",
        "treated_grant_key",
        "treated_project_title",
        "treated_pi_name_raw",
        "treated_org_name",
        "treated_termination_date",
        "treated_nsf_program_name",
        "treated_nsf_primary_program",
        "control_grant_key",
        "control_project_title",
        "control_pi_name_raw",
        "control_org_name",
        "control_program_label",
        "control_program_year",
        "selection_rule",
        "selection_score",
        "selection_rank",
        "year_gap",
        "control_source",
    ]
    for c in keep:
        if c not in grant_df.columns:
            grant_df[c] = ""
    grant_df = grant_df[keep].sort_values(["agency", "treated_grant_key"], na_position="last")
    grant_df.to_csv(OUT_GRANT, index=False, encoding="utf-8-sig")

    rows: list[dict[str, Any]] = []
    for r in grant_df.to_dict("records"):
        treated_names = split_semicolon_names(r.get("treated_pi_name_raw")) or [""]
        control_names = split_semicolon_names(r.get("control_pi_name_raw")) or [""]
        for tname in treated_names:
            for cname in control_names:
                row = dict(r)
                row["treated_pi_name_individual"] = tname
                row["control_pi_name_individual"] = cname
                row["treated_control_pair_id"] = f"{safe(r.get('treated_grant_key'))}=>{safe(r.get('control_grant_key'))}"
                rows.append(row)
    pi_df = pd.DataFrame(rows)
    pi_df.to_csv(OUT_PI, index=False, encoding="utf-8-sig")
    return grant_df, pi_df


def main() -> None:
    args = parse_args()
    configure_paths(args.input, args.output_dir)

    nih_treated, nsf_treated = prepare_treated_tables()
    nih_raw = fetch_nih_raw(nih_treated)
    _, nih_best = clean_nih_candidates(nih_raw, nih_treated)
    nsf_raw = fetch_nsf_raw(nsf_treated)
    _, nsf_best = clean_nsf_candidates(nsf_raw, nsf_treated)
    grant_df, pi_df = build_outputs(nih_best, nsf_best, nih_treated, nsf_treated)

    summary = {
        "inputs": {"treated_combined": str(IN_COMBINED)},
        "treated_counts": {"NIH": int(len(nih_treated)), "NSF": int(len(nsf_treated))},
        "candidate_rows": {"NIH_raw": int(len(nih_raw)), "NSF_raw": int(len(nsf_raw))},
        "grant_matches": int(len(grant_df)),
        "pi_level_rows": int(len(pi_df)),
        "grant_matches_by_agency": {str(k): int(v) for k, v in grant_df["agency"].value_counts().to_dict().items()},
        "treated_covered_by_agency": {str(k): int(v) for k, v in grant_df.groupby("agency")["treated_grant_key"].nunique().to_dict().items()},
        "outputs": {
            "nih_treated": str(OUT_TREATED_NIH),
            "nsf_treated": str(OUT_TREATED_NSF),
            "nih_raw_candidates": str(OUT_NIH_RAW),
            "nsf_raw_candidates": str(OUT_NSF_RAW),
            "nih_clean_candidates": str(OUT_NIH_CLEAN),
            "nsf_clean_candidates": str(OUT_NSF_CLEAN),
            "grant_matches": str(OUT_GRANT),
            "pi_level": str(OUT_PI),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
