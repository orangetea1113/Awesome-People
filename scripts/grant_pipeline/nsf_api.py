from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests


NSF_AWARDS_ENDPOINT = "https://api.nsf.gov/services/v1/awards.json"


@dataclass
class NsfProgramAnchor:
    treated_grant_key: str
    treated_program_label: str
    treated_start_year: int | None
    treated_termination_date: str | None
    treated_pi_name: str | None
    treated_pi_org_name: str | None


def derive_program_anchor(row: dict[str, Any]) -> NsfProgramAnchor:
    primary_raw = row.get("nsf_primary_program")
    program_name_raw = row.get("nsf_program_name")
    primary = "" if pd.isna(primary_raw) else str(primary_raw).strip()
    program_name = "" if pd.isna(program_name_raw) else str(program_name_raw).strip()
    label = program_name or primary
    start_year = None
    value = row.get("start_year")
    try:
        start_year = int(value) if value not in (None, "", "nan") else None
    except ValueError:
        start_year = None
    return NsfProgramAnchor(
        treated_grant_key=str(row.get("grant_key", "")),
        treated_program_label=label,
        treated_start_year=start_year,
        treated_termination_date=row.get("termination_date"),
        treated_pi_name=row.get("pi_name"),
        treated_pi_org_name=row.get("pi_org_name"),
    )


def query_nsf_awards(
    session: requests.Session,
    anchor: NsfProgramAnchor,
    year_window: int = 2,
    timeout_seconds: int = 45,
) -> tuple[str, dict[str, Any] | None, str]:
    if not anchor.treated_program_label:
        return ("skipped_missing_program_anchor", None, "Missing treated program anchor")

    params: dict[str, Any] = {
        "keyword": anchor.treated_program_label,
        "rpp": 1000,
        "offset": 1,
    }
    if anchor.treated_start_year is not None:
        params["dateStart"] = f"01/01/{anchor.treated_start_year - year_window}"
        params["dateEnd"] = f"12/31/{anchor.treated_start_year + year_window}"

    try:
        resp = session.get(NSF_AWARDS_ENDPOINT, params=params, timeout=timeout_seconds)
    except requests.RequestException as exc:
        return ("request_error", None, str(exc))
    if resp.status_code != 200:
        return ("http_error", None, f"HTTP {resp.status_code}")
    try:
        payload = resp.json()
    except ValueError:
        return ("invalid_json", None, "Response was not valid JSON")
    return ("ok", payload, "")


def flatten_award_rows(
    anchor: NsfProgramAnchor, payload: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if not payload:
        return []
    awards = payload.get("response", {}).get("award", [])
    if isinstance(awards, dict):
        awards = [awards]
    if not isinstance(awards, list):
        return []

    rows: list[dict[str, Any]] = []
    for award in awards:
        if not isinstance(award, dict):
            continue
        rows.append(
            {
                "agency": "NSF",
                "treated_grant_key": anchor.treated_grant_key,
                "treated_termination_date": anchor.treated_termination_date,
                "treated_program_label": anchor.treated_program_label,
                "treated_start_year": anchor.treated_start_year,
                "treated_pi_name": anchor.treated_pi_name,
                "treated_pi_org_name": anchor.treated_pi_org_name,
                "grant_key": award.get("id"),
                "project_title": award.get("title"),
                "pi_name": " ".join(
                    [
                        str(award.get("piFirstName") or "").strip(),
                        str(award.get("piLastName") or "").strip(),
                    ]
                ).strip(),
                "pi_last_name": award.get("piLastName"),
                "pi_org_name": award.get("awardeeName"),
                "program_label": award.get("fundProgramName"),
                "program_element": award.get("fundProgramReferenceCode"),
                "award_start_date": award.get("startDate"),
                "award_end_date": award.get("expDate"),
                "funds_obligated_amt": award.get("fundsObligatedAmt"),
                "date": award.get("date"),
                "estimated_total_amt": award.get("estimatedTotalAmt"),
                "awardee_city": award.get("awardeeCity"),
                "awardee_state_code": award.get("awardeeStateCode"),
                "source": "nsf_official_api",
            }
        )
    return rows
