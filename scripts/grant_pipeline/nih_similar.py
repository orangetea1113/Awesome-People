from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


PROJECT_ID_RE = re.compile(r"/project-details/(\d+)")


@dataclass
class NihFetchContext:
    treated_grant_key: str
    appl_id: str | None
    reporter_url: str | None
    treated_project_id: str | None
    termination_date: str | None
    treated_pi_name: str | None
    treated_pi_org_name: str | None


def extract_project_id_from_reporter_url(reporter_url: str | None) -> str | None:
    if not reporter_url:
        return None
    match = PROJECT_ID_RE.search(reporter_url)
    return match.group(1) if match else None


def make_context_from_row(row: dict[str, Any]) -> NihFetchContext:
    reporter_url = row.get("reporter_url")
    project_id = extract_project_id_from_reporter_url(reporter_url)
    appl_id = row.get("appl_id")
    if not project_id and appl_id and str(appl_id).isdigit():
        project_id = str(appl_id)

    return NihFetchContext(
        treated_grant_key=str(row.get("grant_key", "")),
        appl_id=appl_id,
        reporter_url=reporter_url,
        treated_project_id=project_id,
        termination_date=row.get("termination_date"),
        treated_pi_name=row.get("pi_name"),
        treated_pi_org_name=row.get("pi_org_name"),
    )


def fetch_similar_projects(
    context: NihFetchContext,
    session: requests.Session,
    endpoint_url: str,
    timeout_seconds: int = 30,
) -> tuple[str, dict[str, Any] | None, str]:
    if not context.treated_project_id:
        return ("skipped_missing_project_id", None, "No treated project identifier")

    body = {
        "project_id": str(context.treated_project_id),
        "sort_field": "match_score",
        "sort_order": "desc",
        "offset": 0,
    }
    try:
        response = session.post(endpoint_url, json=body, timeout=timeout_seconds)
    except requests.RequestException as exc:
        return ("request_error", None, str(exc))

    if response.status_code != 200:
        return ("http_error", None, f"HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError:
        return ("invalid_json", None, "Response was not valid JSON")
    return ("ok", payload, "")


def save_raw_json(
    raw_dir: Path,
    context: NihFetchContext,
    status: str,
    payload: dict[str, Any] | None,
    error_detail: str,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_key = re.sub(r"[^A-Za-z0-9._-]+", "_", context.treated_grant_key or "unknown")
    out_path = raw_dir / f"{safe_key}.json"
    record = {
        "status": status,
        "error_detail": error_detail,
        "context": context.__dict__,
        "payload": payload,
    }
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def _coalesce(d: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in d and d[key] not in (None, ""):
            return d[key]
    return None


def flatten_payload_rows(
    context: NihFetchContext, payload: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if not payload:
        return []

    result_candidates = []
    for key in ["results", "similar_projects", "items", "data"]:
        value = payload.get(key)
        if isinstance(value, list):
            result_candidates = value
            break
    if not result_candidates and isinstance(payload, list):
        result_candidates = payload

    flattened: list[dict[str, Any]] = []
    for i, item in enumerate(result_candidates):
        if not isinstance(item, dict):
            continue
        rank = _coalesce(item, ["rank", "similarity_rank"])
        if rank in (None, ""):
            rank = i + 1
        flattened.append(
            {
                "treated_grant_key": context.treated_grant_key,
                "treated_project_id": context.treated_project_id,
                "treated_termination_date": context.termination_date,
                "treated_pi_name": context.treated_pi_name,
                "treated_pi_org_name": context.treated_pi_org_name,
                "similar_project_appl_id": _coalesce(item, ["appl_id", "application_id"]),
                "similar_core_project_num": _coalesce(item, ["core_project_num", "core_project_number"]),
                "similar_full_project_num": _coalesce(item, ["full_project_num", "full_project_number"]),
                "similar_project_title": _coalesce(item, ["project_title", "title"]),
                "similar_org_name": _coalesce(item, ["org_name", "organization_name"]),
                "similar_pi_info": _coalesce(item, ["pi_name", "principal_investigators", "pis"]),
                "activity_code": _coalesce(item, ["activity_code"]),
                "fiscal_year": _coalesce(item, ["fiscal_year", "fy"]),
                "is_active": _coalesce(item, ["is_active", "active"]),
                "admin_ic": _coalesce(item, ["admin_ic", "ic_name"]),
                "match_score": _coalesce(item, ["score", "match_score", "similarity_score"]),
                "rank": rank,
                "project_status": _coalesce(item, ["status", "project_status"]),
                "raw_item_json": json.dumps(item, ensure_ascii=False),
                "source": "nih_similar_projects_workflow",
            }
        )
    return flattened
