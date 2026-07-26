from __future__ import annotations

import argparse
from pathlib import Path
import re
import time
from typing import Any

import pandas as pd
import requests

from project_paths import INPUT_DIR, OUTPUT_DIR


IN_CSV = INPUT_DIR / "combined_harmonized_events.csv"
OUT_CSV = OUTPUT_DIR / "combined_harmonized_events_enriched.csv"
OUT_SUMMARY = OUTPUT_DIR / "combined_harmonized_events_enriched_summary.txt"
NIH_RAW = INPUT_DIR / "nih_v3_terminations.csv"

# RePORTER returns at most 500 rows per request; large batches can omit some project_serial_nums.
NIH_PROJECT_NUMS_BATCH = 40
# NSF awards.json returns at most ~25 awards per request regardless of how many ids are listed.
NSF_AWARD_ID_BATCH = 25

HTTP_HEADERS = {
    "User-Agent": "CancelGrantEnrichment/1.0 (research pipeline; contact: local)",
    "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
}


def _safe_str(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"nan", "none", "nat"} else s


def _nonempty(v: Any) -> bool:
    return _safe_str(v) != ""


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _chunk(values: list[str], n: int) -> list[list[str]]:
    return [values[i : i + n] for i in range(0, len(values), n)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich harmonized grants with official NIH and NSF fields.")
    parser.add_argument("--input", type=Path, default=IN_CSV, help="Harmonized input CSV.")
    parser.add_argument("--output", type=Path, default=OUT_CSV, help="Enriched output CSV.")
    parser.add_argument("--summary-output", type=Path, default=OUT_SUMMARY, help="Summary text output.")
    parser.add_argument("--nih-raw", type=Path, default=NIH_RAW, help="Frozen NIH source used by fallback lookups.")
    return parser.parse_args()


def _nih_row_from_best(gid: str, best: dict[str, Any], *, fetch_status: str) -> dict[str, Any]:
    """Build one NIH enrichment row from a RePORTER project record."""
    pis = best.get("principal_investigators") or []
    if not isinstance(pis, list):
        pis = []

    pi_names: list[str] = []
    co_pi_names: list[str] = []
    contact_profile_id = ""
    contact_is_contact_pi = ""
    all_profile_ids: list[str] = []
    all_contact_flags: list[str] = []
    all_titles: list[str] = []

    for p in pis:
        if not isinstance(p, dict):
            continue
        full_name = _safe_str(p.get("full_name"))
        if not full_name:
            full_name = " ".join(
                [x for x in [_safe_str(p.get("first_name")), _safe_str(p.get("middle_name")), _safe_str(p.get("last_name"))] if x]
            ).strip()
        is_contact = bool(p.get("is_contact_pi"))
        pid = _safe_str(p.get("profile_id"))
        ttl = _safe_str(p.get("title"))
        if full_name:
            if is_contact:
                pi_names.append(full_name)
            else:
                co_pi_names.append(full_name)
        if pid:
            all_profile_ids.append(pid)
        all_contact_flags.append("1" if is_contact else "0")
        if ttl:
            all_titles.append(ttl)
        if is_contact and not contact_profile_id:
            contact_profile_id = pid
            contact_is_contact_pi = "1"

    contact_pi_name = _safe_str(best.get("contact_pi_name"))
    if contact_pi_name and contact_pi_name not in pi_names:
        pi_names.insert(0, contact_pi_name)

    org = best.get("organization") or {}
    if not isinstance(org, dict):
        org = {}

    return {
        "grant_id_harmonized": gid,
        "nih_fetch_status": fetch_status,
        "nih_appl_id": _safe_str(best.get("appl_id")),
        "nih_project_num": _safe_str(best.get("project_num")),
        "nih_project_serial_num": _safe_str(best.get("project_serial_num")),
        "nih_contact_pi_name": contact_pi_name,
        "nih_pi_primary_names": " | ".join(_dedupe_keep_order(pi_names)),
        "nih_co_pi_names": " | ".join(_dedupe_keep_order(co_pi_names)),
        "nih_pi_profile_id_contact": contact_profile_id,
        "nih_pi_is_contact_pi": contact_is_contact_pi,
        "nih_pi_profile_ids_all": " | ".join(_dedupe_keep_order(all_profile_ids)),
        "nih_pi_contact_flags_all": " | ".join(all_contact_flags),
        "nih_pi_titles_all": " | ".join(_dedupe_keep_order(all_titles)),
        "nih_pref_terms": _safe_str(best.get("pref_terms")),
        "nih_spending_categories_desc": _safe_str(best.get("spending_categories_desc")),
        "nih_activity_code": _safe_str(best.get("activity_code")),
        "nih_funding_mechanism": _safe_str(best.get("funding_mechanism")),
        "nih_project_detail_url": _safe_str(best.get("project_detail_url")),
        "nih_org_name_official": _safe_str(org.get("org_name")),
        "nih_org_city_official": _safe_str(org.get("org_city")),
        "nih_org_state_official": _safe_str(org.get("org_state")),
        "nih_org_country_official": _safe_str(org.get("org_country")),
        "nih_external_org_id": _safe_str(org.get("external_org_id")),
        "nih_primary_uei": _safe_str(org.get("primary_uei")),
        "nih_org_duns": _safe_str(org.get("org_duns")),
    }


def enrich_nih(nih_ids: list[str], session: requests.Session | None = None) -> pd.DataFrame:
    """
    Fetch NIH official fields from RePORTER:
      - PI identity list with profile_id / is_contact_pi
      - contact_pi_name
      - organization standard IDs
      - pref_terms / spending categories / project URL
    """
    url = "https://api.reporter.nih.gov/v2/projects/search"
    session = session or requests.Session()
    rows: list[dict[str, Any]] = []

    # RePORTER supports list query by project serial numbers
    for batch in _chunk(nih_ids, NIH_PROJECT_NUMS_BATCH):
        payload = {"criteria": {"project_nums": batch}, "offset": 0, "limit": 500}
        try:
            r = session.post(url, json=payload, headers=HTTP_HEADERS, timeout=60)
            if r.status_code != 200:
                for gid in batch:
                    rows.append({"grant_id_harmonized": gid, "nih_fetch_status": f"http_{r.status_code}"})
                continue
            js = r.json()
            results = js.get("results", []) or []
        except requests.RequestException as e:
            for gid in batch:
                rows.append({"grant_id_harmonized": gid, "nih_fetch_status": f"error:{type(e).__name__}"})
            continue
        except Exception as e:  # noqa: BLE001 - preserve historical fallback for malformed payloads
            for gid in batch:
                rows.append({"grant_id_harmonized": gid, "nih_fetch_status": f"error:{type(e).__name__}"})
            continue

        by_serial: dict[str, list[dict[str, Any]]] = {}
        for rec in results:
            serial = _safe_str(rec.get("project_serial_num"))
            if not serial:
                continue
            by_serial.setdefault(serial, []).append(rec)

        for gid in batch:
            recs = by_serial.get(gid, [])
            if not recs:
                rows.append({"grant_id_harmonized": gid, "nih_fetch_status": "not_found"})
                continue

            # choose one "best" record: prefer active, then latest fiscal_year
            def _score(x: dict[str, Any]) -> tuple[int, int, int]:
                is_active = 1 if bool(x.get("is_active")) else 0
                fy = int(x.get("fiscal_year") or 0)
                appl = int(x.get("appl_id") or 0)
                return (is_active, fy, appl)

            best = sorted(recs, key=_score, reverse=True)[0]

            rows.append(_nih_row_from_best(gid, best, fetch_status="ok"))

    return pd.DataFrame(rows)


def enrich_nih_single_project_nums(session: requests.Session, gid: str, *, query: str | None = None) -> dict[str, Any] | None:
    """One-project RePORTER query (retry path). `query` may be core_award_number."""
    q = _safe_str(query) if query is not None else gid
    if not q:
        return None
    url = "https://api.reporter.nih.gov/v2/projects/search"
    try:
        r = session.post(url, json={"criteria": {"project_nums": [q]}, "offset": 0, "limit": 80}, headers=HTTP_HEADERS, timeout=60)
        if r.status_code != 200:
            return {"grant_id_harmonized": gid, "nih_fetch_status": f"http_{r.status_code}"}
        js = r.json()
        results = js.get("results", []) or []
    except requests.RequestException as e:
        return {"grant_id_harmonized": gid, "nih_fetch_status": f"error:{type(e).__name__}"}
    except Exception as e:  # noqa: BLE001 - preserve historical fallback for malformed payloads
        return {"grant_id_harmonized": gid, "nih_fetch_status": f"error:{type(e).__name__}"}

    recs = [x for x in results if _safe_str(x.get("project_serial_num")) == gid]
    if not recs:
        recs = [x for x in results if q in {_safe_str(x.get("core_project_num")), _safe_str(x.get("project_num"))}]
    if not recs:
        return {"grant_id_harmonized": gid, "nih_fetch_status": "not_found"}

    def _score(x: dict[str, Any]) -> tuple[int, int, int]:
        is_active = 1 if bool(x.get("is_active")) else 0
        fy = int(x.get("fiscal_year") or 0)
        appl = int(x.get("appl_id") or 0)
        return (is_active, fy, appl)

    best = sorted(recs, key=_score, reverse=True)[0]
    row = _nih_row_from_best(gid, best, fetch_status="ok_single_retry")
    return row


def enrich_nih_retry_missing(session: requests.Session, nih_en: pd.DataFrame) -> pd.DataFrame:
    """Second pass: per-id query + optional core_award_number from nih_v3."""
    raw = pd.read_csv(NIH_RAW, dtype=str, low_memory=False)
    raw["grant_id"] = raw["grant_id"].fillna("").astype(str).str.strip()
    raw["core_award_number"] = raw["core_award_number"].fillna("").astype(str).str.strip()
    core_map = raw.set_index("grant_id")["core_award_number"].to_dict()

    miss_idx = nih_en.index[nih_en["nih_fetch_status"].fillna("") == "not_found"].tolist()
    for idx in miss_idx:
        gid = _safe_str(nih_en.at[idx, "grant_id_harmonized"])
        if not gid:
            continue
        row = enrich_nih_single_project_nums(session, gid)
        if row and row.get("nih_fetch_status", "").startswith("ok"):
            for k, v in row.items():
                nih_en.at[idx, k] = v
            continue
        core = _safe_str(core_map.get(gid))
        if core and core.upper() != gid.upper():
            row2 = enrich_nih_single_project_nums(session, gid, query=core)
            if row2 and row2.get("nih_fetch_status", "").startswith("ok"):
                for k, v in row2.items():
                    nih_en.at[idx, k] = v
        time.sleep(0.05)
    return nih_en


def enrich_nih_by_appl_ids(grant_ids: list[str]) -> pd.DataFrame:
    """
    Fallback for NIH not-found rows:
      grant_id -> reporter_url -> appl_id -> RePORTER search by appl_ids
    """
    raw = pd.read_csv(NIH_RAW, dtype=str, low_memory=False, usecols=["grant_id", "reporter_url"])
    raw["grant_id"] = raw["grant_id"].fillna("").astype(str).str.strip()
    raw["reporter_url"] = raw["reporter_url"].fillna("").astype(str).str.strip()
    sub = raw[raw["grant_id"].isin(grant_ids)].copy()
    appl_map: dict[str, int] = {}
    for _, r in sub.iterrows():
        gid = r["grant_id"]
        url = r["reporter_url"]
        if not gid or not url:
            continue
        m = re.search(r"/project-details/(\d+)", url)
        if not m:
            continue
        appl_map[gid] = int(m.group(1))

    if not appl_map:
        return pd.DataFrame(columns=["grant_id_harmonized", "nih_fetch_status_fb"])

    session = requests.Session()
    url = "https://api.reporter.nih.gov/v2/projects/search"
    rows: list[dict[str, Any]] = []

    gid_by_appl = {v: k for k, v in appl_map.items()}
    appl_ids = list(gid_by_appl.keys())
    for batch in _chunk([str(a) for a in appl_ids], 120):
        b_int = [int(x) for x in batch]
        payload = {"criteria": {"appl_ids": b_int}, "offset": 0, "limit": 500}
        try:
            r = session.post(url, json=payload, headers=HTTP_HEADERS, timeout=60)
            if r.status_code != 200:
                for a in b_int:
                    gid = gid_by_appl.get(a, "")
                    rows.append({"grant_id_harmonized": gid, "nih_fetch_status_fb": f"http_{r.status_code}"})
                continue
            js = r.json()
            recs = js.get("results", []) or []
        except requests.RequestException as e:
            for a in b_int:
                gid = gid_by_appl.get(a, "")
                rows.append({"grant_id_harmonized": gid, "nih_fetch_status_fb": f"error:{type(e).__name__}"})
            continue
        except Exception as e:  # noqa: BLE001 - preserve historical fallback for malformed payloads
            for a in b_int:
                gid = gid_by_appl.get(a, "")
                rows.append({"grant_id_harmonized": gid, "nih_fetch_status_fb": f"error:{type(e).__name__}"})
            continue

        by_appl: dict[int, dict[str, Any]] = {}
        for rec in recs:
            aid = rec.get("appl_id")
            if isinstance(aid, int):
                by_appl[aid] = rec

        for a in b_int:
            gid = gid_by_appl.get(a, "")
            rec = by_appl.get(a)
            if not gid:
                continue
            if not rec:
                rows.append({"grant_id_harmonized": gid, "nih_fetch_status_fb": "not_found"})
                continue

            pis = rec.get("principal_investigators") or []
            if not isinstance(pis, list):
                pis = []
            pi_names: list[str] = []
            co_pi_names: list[str] = []
            contact_profile_id = ""
            all_profile_ids: list[str] = []
            all_contact_flags: list[str] = []
            all_titles: list[str] = []
            for p in pis:
                if not isinstance(p, dict):
                    continue
                full_name = _safe_str(p.get("full_name"))
                if not full_name:
                    full_name = " ".join(
                        [x for x in [_safe_str(p.get("first_name")), _safe_str(p.get("middle_name")), _safe_str(p.get("last_name"))] if x]
                    ).strip()
                is_contact = bool(p.get("is_contact_pi"))
                pid = _safe_str(p.get("profile_id"))
                ttl = _safe_str(p.get("title"))
                if full_name:
                    if is_contact:
                        pi_names.append(full_name)
                    else:
                        co_pi_names.append(full_name)
                if pid:
                    all_profile_ids.append(pid)
                all_contact_flags.append("1" if is_contact else "0")
                if ttl:
                    all_titles.append(ttl)
                if is_contact and not contact_profile_id:
                    contact_profile_id = pid

            org = rec.get("organization") or {}
            if not isinstance(org, dict):
                org = {}
            contact_pi_name = _safe_str(rec.get("contact_pi_name"))
            if contact_pi_name and contact_pi_name not in pi_names:
                pi_names.insert(0, contact_pi_name)

            rows.append(
                {
                    "grant_id_harmonized": gid,
                    "nih_fetch_status_fb": "ok",
                    "nih_appl_id_fb": _safe_str(rec.get("appl_id")),
                    "nih_project_num_fb": _safe_str(rec.get("project_num")),
                    "nih_contact_pi_name_fb": contact_pi_name,
                    "nih_pi_primary_names_fb": " | ".join(_dedupe_keep_order(pi_names)),
                    "nih_co_pi_names_fb": " | ".join(_dedupe_keep_order(co_pi_names)),
                    "nih_pi_profile_id_contact_fb": contact_profile_id,
                    "nih_pi_profile_ids_all_fb": " | ".join(_dedupe_keep_order(all_profile_ids)),
                    "nih_pi_contact_flags_all_fb": " | ".join(all_contact_flags),
                    "nih_pi_titles_all_fb": " | ".join(_dedupe_keep_order(all_titles)),
                    "nih_pref_terms_fb": _safe_str(rec.get("pref_terms")),
                    "nih_spending_categories_desc_fb": _safe_str(rec.get("spending_categories_desc")),
                    "nih_activity_code_fb": _safe_str(rec.get("activity_code")),
                    "nih_funding_mechanism_fb": _safe_str(rec.get("funding_mechanism")),
                    "nih_project_detail_url_fb": _safe_str(rec.get("project_detail_url")),
                    "nih_org_name_official_fb": _safe_str(org.get("org_name")),
                    "nih_org_city_official_fb": _safe_str(org.get("org_city")),
                    "nih_org_state_official_fb": _safe_str(org.get("org_state")),
                    "nih_org_country_official_fb": _safe_str(org.get("org_country")),
                    "nih_external_org_id_fb": _safe_str(org.get("external_org_id")),
                    "nih_primary_uei_fb": _safe_str(org.get("primary_uei")),
                    "nih_org_duns_fb": _safe_str(org.get("org_duns")),
                }
            )

    return pd.DataFrame(rows)


def _nsf_row_from_award(gid: str, a: dict[str, Any], *, fetch_status: str) -> dict[str, Any]:
    co_raw = a.get("coPDPI")
    if isinstance(co_raw, list):
        co_text = " | ".join([_safe_str(x) for x in co_raw if _safe_str(x)])
    else:
        co_text = _safe_str(co_raw)
    co_emails: list[str] = []
    for token in co_text.replace(";", " ").replace(",", " ").split():
        if "@" in token and "." in token:
            co_emails.append(token.strip("()[]{}<>"))
    return {
        "grant_id_harmonized": gid,
        "nsf_fetch_status": fetch_status,
        "nsf_pd_pi_name_official": _safe_str(a.get("pdPIName")),
        "nsf_pi_first_name_official": _safe_str(a.get("piFirstName")),
        "nsf_pi_last_name_official": _safe_str(a.get("piLastName")),
        "nsf_pi_email_official": _safe_str(a.get("piEmail")),
        "nsf_co_pi_raw_official": co_text,
        "nsf_co_pi_emails_official": " | ".join(_dedupe_keep_order(co_emails)),
        "nsf_awardee_name_official": _safe_str(a.get("awardeeName")),
        "nsf_awardee_city_official": _safe_str(a.get("awardeeCity")),
        "nsf_awardee_state_official": _safe_str(a.get("awardeeStateCode")),
        "nsf_title_official": _safe_str(a.get("title")),
        "nsf_abstract_official": _safe_str(a.get("abstractText")),
        "nsf_start_date_official": _safe_str(a.get("startDate")),
        "nsf_exp_date_official": _safe_str(a.get("expDate")),
        "nsf_program_element_code": _safe_str(a.get("elemCode")),
        "nsf_program_reference_code": _safe_str(a.get("prgRefCode")),
        "nsf_officer_name_official": _safe_str(a.get("poName")),
        "nsf_officer_email_official": _safe_str(a.get("poEmail")),
    }


def enrich_nsf(nsf_ids: list[str], session: requests.Session | None = None) -> pd.DataFrame:
    """
    Fetch NSF official fields from awards API.
    NSF returns at most ~25 awards per request; keep batches small.
    """
    session = session or requests.Session()
    rows: list[dict[str, Any]] = []

    for batch in _chunk(nsf_ids, NSF_AWARD_ID_BATCH):
        url = "https://api.nsf.gov/services/v1/awards.json?id=" + ",".join(batch)
        try:
            r = session.get(url, headers=HTTP_HEADERS, timeout=60)
            if r.status_code != 200:
                for gid in batch:
                    rows.append({"grant_id_harmonized": gid, "nsf_fetch_status": f"http_{r.status_code}"})
                continue
            js = r.json()
            awards = (js.get("response", {}) or {}).get("award", []) or []
        except requests.RequestException as e:
            for gid in batch:
                rows.append({"grant_id_harmonized": gid, "nsf_fetch_status": f"error:{type(e).__name__}"})
            continue
        except Exception as e:  # noqa: BLE001 - preserve historical fallback for malformed payloads
            for gid in batch:
                rows.append({"grant_id_harmonized": gid, "nsf_fetch_status": f"error:{type(e).__name__}"})
            continue

        by_id: dict[str, dict[str, Any]] = {}
        for a in awards:
            aid = _safe_str(a.get("id"))
            if aid:
                by_id[aid] = a

        for gid in batch:
            a = by_id.get(gid)
            if not a:
                rows.append({"grant_id_harmonized": gid, "nsf_fetch_status": "not_found"})
                continue

            rows.append(_nsf_row_from_award(gid, a, fetch_status="ok"))

    return pd.DataFrame(rows)


def enrich_nsf_single_api(session: requests.Session, gid: str) -> dict[str, Any] | None:
    url = f"https://api.nsf.gov/services/v1/awards.json?id={gid}"
    try:
        r = session.get(url, headers=HTTP_HEADERS, timeout=60)
        if r.status_code != 200:
            return {"grant_id_harmonized": gid, "nsf_fetch_status": f"http_{r.status_code}"}
        js = r.json()
        awards = (js.get("response", {}) or {}).get("award", []) or []
    except requests.RequestException as e:
        return {"grant_id_harmonized": gid, "nsf_fetch_status": f"error:{type(e).__name__}"}
    except Exception as e:  # noqa: BLE001 - preserve historical fallback for malformed payloads
        return {"grant_id_harmonized": gid, "nsf_fetch_status": f"error:{type(e).__name__}"}
    if not awards:
        return {"grant_id_harmonized": gid, "nsf_fetch_status": "not_found"}
    a = awards[0]
    return _nsf_row_from_award(gid, a, fetch_status="ok_single_retry")


def scrape_nsf_award_html(session: requests.Session, gid: str) -> dict[str, Any] | None:
    """Parse PI/title from AwardSearch HTML when JSON API still fails."""
    url = f"https://www.nsf.gov/awardsearch/show-award?AWD_ID={gid}"
    try:
        r = session.get(url, headers=HTTP_HEADERS, timeout=45)
        if r.status_code != 200:
            return {"grant_id_harmonized": gid, "nsf_fetch_status": f"html_http_{r.status_code}"}
        text = r.text
    except requests.RequestException as e:
        return {"grant_id_harmonized": gid, "nsf_fetch_status": f"html_error:{type(e).__name__}"}
    except Exception as e:  # noqa: BLE001 - preserve historical fallback for malformed payloads
        return {"grant_id_harmonized": gid, "nsf_fetch_status": f"html_error:{type(e).__name__}"}

    # Embedded JSON often includes pdPIName / piEmail
    m = re.search(r'"pdPIName"\s*:\s*"([^"\\]+)"', text)
    pi = m.group(1).strip() if m else ""
    m2 = re.search(r'"piEmail"\s*:\s*"([^"\\]+)"', text)
    em = m2.group(1).strip() if m2 else ""
    m3 = re.search(r'"awardeeName"\s*:\s*"([^"\\]+)"', text)
    org = m3.group(1).strip() if m3 else ""
    m4 = re.search(r'"title"\s*:\s*"([^"\\]{5,400})"', text)
    title = m4.group(1).strip() if m4 else ""

    if not pi and not title:
        return {"grant_id_harmonized": gid, "nsf_fetch_status": "html_parse_empty"}

    row: dict[str, Any] = {
        "grant_id_harmonized": gid,
        "nsf_fetch_status": "ok_html_fallback",
        "nsf_pd_pi_name_official": pi,
        "nsf_pi_email_official": em,
        "nsf_awardee_name_official": org,
        "nsf_title_official": title,
    }
    return row


def enrich_nsf_retry_missing(session: requests.Session, nsf_en: pd.DataFrame) -> pd.DataFrame:
    miss_idx = nsf_en.index[nsf_en["nsf_fetch_status"].fillna("") == "not_found"].tolist()
    for idx in miss_idx:
        gid = _safe_str(nsf_en.at[idx, "grant_id_harmonized"])
        if not gid:
            continue
        row = enrich_nsf_single_api(session, gid)
        if row and _safe_str(row.get("nsf_fetch_status", "")).startswith("ok"):
            for k, v in row.items():
                nsf_en.at[idx, k] = v
            time.sleep(0.05)
            continue
        row2 = scrape_nsf_award_html(session, gid)
        if row2 and _safe_str(row2.get("nsf_fetch_status", "")).startswith("ok"):
            # merge non-empty into existing columns
            for k, v in row2.items():
                if k == "grant_id_harmonized":
                    continue
                cur = _safe_str(nsf_en.at[idx, k]) if k in nsf_en.columns else ""
                if not cur and v is not None and _safe_str(v):
                    nsf_en.at[idx, k] = v
            nsf_en.at[idx, "nsf_fetch_status"] = row2.get("nsf_fetch_status", "ok_html_fallback")
        time.sleep(0.08)
    return nsf_en


def main() -> None:
    global IN_CSV, OUT_CSV, OUT_SUMMARY, NIH_RAW
    args = parse_args()
    IN_CSV = args.input
    OUT_CSV = args.output
    OUT_SUMMARY = args.summary_output
    NIH_RAW = args.nih_raw

    df = pd.read_csv(IN_CSV, dtype=str, low_memory=False)
    df["grant_id_harmonized"] = df["grant_id_harmonized"].fillna("").astype(str).str.strip()

    nih_ids = (
        df.loc[df["agency_source"] == "NIH", "grant_id_harmonized"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )
    nsf_ids = (
        df.loc[df["agency_source"] == "NSF", "grant_id_harmonized"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )

    session = requests.Session()
    nih_en = enrich_nih(nih_ids, session=session)
    if not nih_en.empty:
        nih_en = enrich_nih_retry_missing(session, nih_en)

    nsf_en = enrich_nsf(nsf_ids, session=session)
    if not nsf_en.empty:
        nsf_en = enrich_nsf_retry_missing(session, nsf_en)

    # NIH fallback for not-found via reporter_url->appl_id (official RePORTER only)
    nih_ok = nih_en["nih_fetch_status"].fillna("").astype(str).str.startswith("ok") if not nih_en.empty else pd.Series(dtype=bool)
    nih_missing_ids = (
        nih_en.loc[~nih_ok, "grant_id_harmonized"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
        if not nih_en.empty
        else []
    )
    if nih_missing_ids:
        nih_fb = enrich_nih_by_appl_ids(nih_missing_ids)
        if not nih_fb.empty:
            nih_en = nih_en.merge(nih_fb, on="grant_id_harmonized", how="left")
            mask = ~nih_en["nih_fetch_status"].fillna("").astype(str).str.startswith("ok")
            # fill selected fields from fallback
            fill_pairs = [
                ("nih_contact_pi_name", "nih_contact_pi_name_fb"),
                ("nih_pi_primary_names", "nih_pi_primary_names_fb"),
                ("nih_co_pi_names", "nih_co_pi_names_fb"),
                ("nih_pi_profile_id_contact", "nih_pi_profile_id_contact_fb"),
                ("nih_pi_profile_ids_all", "nih_pi_profile_ids_all_fb"),
                ("nih_pi_contact_flags_all", "nih_pi_contact_flags_all_fb"),
                ("nih_pi_titles_all", "nih_pi_titles_all_fb"),
                ("nih_pref_terms", "nih_pref_terms_fb"),
                ("nih_spending_categories_desc", "nih_spending_categories_desc_fb"),
                ("nih_activity_code", "nih_activity_code_fb"),
                ("nih_funding_mechanism", "nih_funding_mechanism_fb"),
                ("nih_project_detail_url", "nih_project_detail_url_fb"),
                ("nih_org_name_official", "nih_org_name_official_fb"),
                ("nih_org_city_official", "nih_org_city_official_fb"),
                ("nih_org_state_official", "nih_org_state_official_fb"),
                ("nih_org_country_official", "nih_org_country_official_fb"),
                ("nih_external_org_id", "nih_external_org_id_fb"),
                ("nih_primary_uei", "nih_primary_uei_fb"),
                ("nih_org_duns", "nih_org_duns_fb"),
            ]
            for dst, src in fill_pairs:
                if dst not in nih_en.columns:
                    nih_en[dst] = ""
                if src in nih_en.columns:
                    dst_empty = nih_en[dst].fillna("").astype(str).str.strip().eq("")
                    src_nonempty = nih_en[src].fillna("").astype(str).str.strip().ne("")
                    mfill = mask & dst_empty & src_nonempty
                    nih_en.loc[mfill, dst] = nih_en.loc[mfill, src]
            if "nih_fetch_status_fb" in nih_en.columns:
                ok_fb = mask & nih_en["nih_fetch_status_fb"].fillna("").eq("ok")
                nih_en.loc[ok_fb, "nih_fetch_status"] = "ok_fallback_appl_id"

    en = pd.concat([nih_en, nsf_en], ignore_index=True)
    out = df.merge(en, on="grant_id_harmonized", how="left")
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    lines: list[str] = []
    lines.append("Combined official enrichment summary")
    lines.append(f"input_rows: {len(df)}")
    lines.append(f"output_rows: {len(out)}")
    lines.append("")
    lines.append(f"nih_unique_ids: {len(nih_ids)}")
    if "nih_fetch_status" in out.columns:
        s = out.loc[out["agency_source"] == "NIH", "nih_fetch_status"].fillna("missing").value_counts()
        lines.append("nih_fetch_status:")
        for k, v in s.items():
            lines.append(f"  {k}: {int(v)}")
        lines.append(
            "nih_with_contact_profile_id: "
            + str(
                int(
                    out.loc[(out["agency_source"] == "NIH") & out["nih_pi_profile_id_contact"].fillna("").astype(str).str.strip().ne(""), :].shape[0]
                )
            )
        )
    lines.append("")
    lines.append(f"nsf_unique_ids: {len(nsf_ids)}")
    if "nsf_fetch_status" in out.columns:
        s2 = out.loc[out["agency_source"] == "NSF", "nsf_fetch_status"].fillna("missing").value_counts()
        lines.append("nsf_fetch_status:")
        for k, v in s2.items():
            lines.append(f"  {k}: {int(v)}")
        lines.append(
            "nsf_with_pi_email: "
            + str(
                int(
                    out.loc[(out["agency_source"] == "NSF") & out["nsf_pi_email_official"].fillna("").astype(str).str.strip().ne(""), :].shape[0]
                )
            )
        )
        lines.append(
            "nsf_with_co_pi_raw: "
            + str(
                int(
                    out.loc[(out["agency_source"] == "NSF") & out["nsf_co_pi_raw_official"].fillna("").astype(str).str.strip().ne(""), :].shape[0]
                )
            )
        )

    OUT_SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_SUMMARY}")


if __name__ == "__main__":
    main()

