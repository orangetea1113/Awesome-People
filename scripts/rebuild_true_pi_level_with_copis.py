from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import requests

import enrich_official_fields as off
from project_paths import OUTPUT_DIR


IN_TREATED = OUTPUT_DIR / "treated_official_pi_enriched_combined.csv"
IN_GRANT = OUTPUT_DIR / "control_oldlogic_official_treated_grant_matches.csv"
OUT_PI = OUTPUT_DIR / "control_oldlogic_official_treated_pi_level.csv"
OUT_SUMMARY = OUTPUT_DIR / "control_oldlogic_official_treated_true_pi_summary.json"
TREATED_REQUIRED_COLS = ["grant_id_harmonized", "agency"]
GRANT_REQUIRED_COLS = ["agency", "treated_grant_key", "control_grant_key"]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild true PI-level treated/control Cartesian pairs with co-PIs.")
    parser.add_argument("--treated-input", type=Path, default=IN_TREATED)
    parser.add_argument("--grant-input", type=Path, default=IN_GRANT)
    parser.add_argument("--output", type=Path, default=OUT_PI)
    parser.add_argument("--summary-output", type=Path, default=OUT_SUMMARY)
    return parser.parse_args()


def safe(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"", "nan", "none", "nat"} else s


def split_multi(raw: Any, separators: str = r"\||;") -> list[str]:
    s = safe(raw)
    if not s:
        return []
    parts = re.split(rf"\s*(?:{separators})\s*", s)
    return [p.strip(" ;,") for p in parts if safe(p)]


def comma_style_name(raw: Any) -> str:
    s = safe(raw)
    if not s:
        return ""
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) >= 2:
            last = re.sub(r"\s+", " ", parts[0]).strip()
            first = re.sub(r"\s+", " ", parts[1]).strip()
            return f"{last.upper()}, {first.upper()}".strip()
    toks = re.sub(r"\s+", " ", s).strip().split(" ")
    if len(toks) == 1:
        return toks[0].upper()
    first = " ".join(toks[:-1]).upper()
    last = toks[-1].upper()
    return f"{last}, {first}".strip()


def clean_nsf_name_piece(piece: str) -> tuple[str, bool]:
    p = safe(piece)
    if not p:
        return ("", False)
    is_former = bool(re.search(r"\bFORMER\b", p, flags=re.I))
    p = EMAIL_RE.sub("", p)
    p = re.sub(r"\(\s*FORMER\s*\)", "", p, flags=re.I)
    p = re.sub(r"\(\s*CO[- ]?PI\s*\)", "", p, flags=re.I)
    p = re.sub(r"\(\s*PI\s*\)", "", p, flags=re.I)
    p = re.sub(r"\s+", " ", p).strip(" ;,")
    return (p, is_former)


def dedupe_people(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for r in rows:
        key = (safe(r.get("investigator_name")), safe(r.get("investigator_role")))
        if not key[0]:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def choose_best_nih_record(recs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not recs:
        return None

    def score(x: dict[str, Any]) -> tuple[int, int, int]:
        is_active = 1 if bool(x.get("is_active")) else 0
        fy = int(x.get("fiscal_year") or 0)
        appl = int(x.get("appl_id") or 0)
        return (is_active, fy, appl)

    return sorted(recs, key=score, reverse=True)[0]


def extract_nih_people_from_record(rec: dict[str, Any]) -> list[dict[str, str]]:
    people: list[dict[str, str]] = []
    pis = rec.get("principal_investigators") or []
    if not isinstance(pis, list):
        pis = []
    for p in pis:
        if not isinstance(p, dict):
            continue
        full_name = safe(p.get("full_name"))
        if not full_name:
            full_name = " ".join(
                [x for x in [safe(p.get("first_name")), safe(p.get("middle_name")), safe(p.get("last_name"))] if x]
            ).strip()
        name2 = comma_style_name(full_name)
        if not name2:
            continue
        role = "pi" if bool(p.get("is_contact_pi")) else "co_pi"
        people.append(
            {
                "investigator_name": name2,
                "investigator_name_original": full_name,
                "investigator_role": role,
                "investigator_source": "control_nih_reporter",
            }
        )
    return dedupe_people(people)


def build_treated_people_map(treated: pd.DataFrame) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    for _, row in treated.iterrows():
        gid = safe(row.get("grant_id_harmonized"))
        agency = safe(row.get("agency")).upper()
        if not gid or agency not in {"NIH", "NSF"}:
            continue
        people: list[dict[str, str]] = []
        if agency == "NIH":
            primary_raw = safe(row.get("nih_contact_pi_name")) or safe(row.get("nih_pi_primary_names"))
            for name in split_multi(primary_raw, separators=r"\|"):
                name2 = comma_style_name(name)
                if name2:
                    people.append(
                        {
                            "investigator_name": name2,
                            "investigator_name_original": safe(name),
                            "investigator_role": "pi",
                            "investigator_source": "treated_nih_official",
                        }
                    )
            for name in split_multi(row.get("nih_co_pi_names"), separators=r"\|"):
                name2 = comma_style_name(name)
                if name2:
                    people.append(
                        {
                            "investigator_name": name2,
                            "investigator_name_original": safe(name),
                            "investigator_role": "co_pi",
                            "investigator_source": "treated_nih_official",
                        }
                    )
        else:
            for name in split_multi(row.get("nsf_pd_pi_name_official"), separators=r"\|"):
                raw_name, is_former = clean_nsf_name_piece(name)
                if is_former:
                    continue
                name2 = comma_style_name(raw_name)
                if name2:
                    people.append(
                        {
                            "investigator_name": name2,
                            "investigator_name_original": safe(name),
                            "investigator_role": "pi",
                            "investigator_source": "treated_nsf_official",
                        }
                    )
            for name in split_multi(row.get("nsf_co_pi_raw_official"), separators=r"\|"):
                raw_name, is_former = clean_nsf_name_piece(name)
                if is_former:
                    continue
                name2 = comma_style_name(raw_name)
                if name2:
                    people.append(
                        {
                            "investigator_name": name2,
                            "investigator_name_original": safe(name),
                            "investigator_role": "co_pi",
                            "investigator_source": "treated_nsf_official",
                        }
                    )
        out[gid] = dedupe_people(people)
    return out


def build_nih_control_people_map(grants: pd.DataFrame) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    sub = grants[grants["agency"] == "NIH"].copy()
    ids = (
        sub["control_grant_key"]
        .fillna("")
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )
    ids = [x for x in ids if x]
    session = requests.Session()
    batch_size = 40

    fallback_names: dict[str, str] = (
        sub[["control_grant_key", "control_pi_name_raw"]]
        .drop_duplicates("control_grant_key", keep="first")
        .set_index("control_grant_key")["control_pi_name_raw"]
        .to_dict()
    )

    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        try:
            r = session.post(
                "https://api.reporter.nih.gov/v2/projects/search",
                json={"criteria": {"project_nums": batch}, "offset": 0, "limit": 500},
                headers=off.HTTP_HEADERS,
                timeout=60,
            )
            recs = r.json().get("results", []) if r.status_code == 200 else []
        except requests.RequestException:
            recs = []
        except Exception:  # noqa: BLE001 - preserve fallback on malformed API payloads
            recs = []

        recs_by_query: dict[str, list[dict[str, Any]]] = {q: [] for q in batch}
        for rec in recs:
            keys = {
                safe(rec.get("core_project_num")),
                safe(rec.get("project_num")),
                safe(rec.get("project_serial_num")),
            }
            for q in batch:
                if q in keys:
                    recs_by_query.setdefault(q, []).append(rec)

        for q in batch:
            best = choose_best_nih_record(recs_by_query.get(q, []))
            if best:
                out[q] = extract_nih_people_from_record(best)
            else:
                people: list[dict[str, str]] = []
                for name in split_multi(fallback_names.get(q, ""), separators=r";"):
                    name2 = comma_style_name(name)
                    if name2:
                        people.append(
                            {
                                "investigator_name": name2,
                                "investigator_name_original": safe(name),
                                "investigator_role": "pi_or_copi",
                                "investigator_source": "control_nih_similar_projects_fallback",
                            }
                        )
                out[q] = dedupe_people(people)
    return out


def build_nsf_control_people_map(grants: pd.DataFrame) -> dict[str, list[dict[str, str]]]:
    ids = (
        grants.loc[grants["agency"] == "NSF", "control_grant_key"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    ids = [x for x in ids.drop_duplicates().tolist() if x]
    session = requests.Session()
    en = off.enrich_nsf(ids, session=session)
    if not en.empty:
        en = off.enrich_nsf_retry_missing(session, en)

    out: dict[str, list[dict[str, str]]] = {}
    for _, row in en.iterrows():
        gid = safe(row.get("grant_id_harmonized"))
        if not gid:
            continue
        people: list[dict[str, str]] = []
        pi_name = safe(row.get("nsf_pd_pi_name_official")) or " ".join(
            [safe(row.get("nsf_pi_first_name_official")), safe(row.get("nsf_pi_last_name_official"))]
        ).strip()
        if pi_name:
            name2 = comma_style_name(pi_name)
            if name2:
                people.append(
                    {
                        "investigator_name": name2,
                        "investigator_name_original": pi_name,
                        "investigator_role": "pi",
                        "investigator_source": "control_nsf_official",
                    }
                )
        for name in split_multi(row.get("nsf_co_pi_raw_official"), separators=r"\|"):
            raw_name, is_former = clean_nsf_name_piece(name)
            if is_former:
                continue
            name2 = comma_style_name(raw_name)
            if name2:
                people.append(
                    {
                        "investigator_name": name2,
                        "investigator_name_original": safe(name),
                        "investigator_role": "co_pi",
                        "investigator_source": "control_nsf_official",
                    }
                )
        out[gid] = dedupe_people(people)
    return out


def main() -> None:
    global IN_TREATED, IN_GRANT, OUT_PI, OUT_SUMMARY
    args = parse_args()
    IN_TREATED = args.treated_input
    IN_GRANT = args.grant_input
    OUT_PI = args.output
    OUT_SUMMARY = args.summary_output

    treated = pd.read_csv(IN_TREATED, dtype=str, low_memory=False)
    grants = pd.read_csv(IN_GRANT, dtype=str, low_memory=False)
    missing_treated = [c for c in TREATED_REQUIRED_COLS if c not in treated.columns]
    if missing_treated:
        raise ValueError(f"treated input missing required columns: {missing_treated}")
    missing_grants = [c for c in GRANT_REQUIRED_COLS if c not in grants.columns]
    if missing_grants:
        raise ValueError(f"grant input missing required columns: {missing_grants}")

    treated_people = build_treated_people_map(treated)
    nih_control_people = build_nih_control_people_map(grants)
    nsf_control_people = build_nsf_control_people_map(grants)

    rows: list[dict[str, str]] = []
    for _, row in grants.iterrows():
        agency = safe(row.get("agency")).upper()
        treated_gid = safe(row.get("treated_grant_key"))
        control_gid = safe(row.get("control_grant_key"))
        tpeople = treated_people.get(treated_gid, [])
        if agency == "NIH":
            cpeople = nih_control_people.get(control_gid, [])
        else:
            cpeople = nsf_control_people.get(control_gid, [])
        if not tpeople:
            tpeople = [
                {
                    "investigator_name": comma_style_name(row.get("treated_pi_name_raw")),
                    "investigator_name_original": safe(row.get("treated_pi_name_raw")),
                    "investigator_role": "pi_unknown",
                    "investigator_source": "treated_fallback",
                }
            ]
        if not cpeople:
            cpeople = [
                {
                    "investigator_name": comma_style_name(row.get("control_pi_name_raw")),
                    "investigator_name_original": safe(row.get("control_pi_name_raw")),
                    "investigator_role": "pi_unknown",
                    "investigator_source": "control_fallback",
                }
            ]
        for tp in tpeople:
            for cp in cpeople:
                out = row.to_dict()
                out["treated_pi_name_individual"] = safe(tp.get("investigator_name"))
                out["treated_pi_name_individual_original"] = safe(tp.get("investigator_name_original"))
                out["treated_investigator_role"] = safe(tp.get("investigator_role"))
                out["treated_investigator_source"] = safe(tp.get("investigator_source"))
                out["control_pi_name_individual"] = safe(cp.get("investigator_name"))
                out["control_pi_name_individual_original"] = safe(cp.get("investigator_name_original"))
                out["control_investigator_role"] = safe(cp.get("investigator_role"))
                out["control_investigator_source"] = safe(cp.get("investigator_source"))
                out["treated_control_pair_id"] = f"{treated_gid}=>{control_gid}"
                rows.append(out)

    pi_df = pd.DataFrame(rows)
    pi_df.to_csv(OUT_PI, index=False, encoding="utf-8-sig")

    summary = {
        "grant_rows": int(len(grants)),
        "pi_level_rows": int(len(pi_df)),
        "treated_people_nonempty": int(pi_df["treated_pi_name_individual"].fillna("").astype(str).str.strip().ne("").sum()),
        "control_people_nonempty": int(pi_df["control_pi_name_individual"].fillna("").astype(str).str.strip().ne("").sum()),
        "treated_role_counts": pi_df["treated_investigator_role"].fillna("missing").value_counts().to_dict(),
        "control_role_counts": pi_df["control_investigator_role"].fillna("missing").value_counts().to_dict(),
        "outputs": {"pi_level": str(OUT_PI)},
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
