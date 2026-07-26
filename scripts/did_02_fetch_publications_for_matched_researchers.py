"""Fetch and cache Dimensions publications for matched researchers.

The script queries researcher IDs in batches, stores one CSV per researcher,
and records only successful researcher fetches in the done checkpoint. It then
rebuilds the aggregate publication CSV from the cache.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from dimensions_common import (
    DimensionsClient,
    safe,
    save_csv_atomic,
    save_json_atomic,
)
from project_paths import OUTPUT_DIR

ANCHOR_CSV = OUTPUT_DIR / "did_investigator_anchor_table.csv"
CACHE_DIR = OUTPUT_DIR / "did_pubs_cache"
DONE_FILE = CACHE_DIR / ".done_researchers.csv"
AGG_CSV = OUTPUT_DIR / "did_publications.csv"
STATUS_JSON = OUTPUT_DIR / "did_publications_fetch_status.json"

PAGE_SIZE = 1000
MAX_PAGES = 60
BATCH_SIZE_DEFAULT = 40
MIN_YEAR_DEFAULT = 2005
MAX_YEAR_DEFAULT = 2026

FIELDS = (
    "id+doi+title+abstract+type+year+date+times_cited+journal+"
    "research_orgs+funders+supporting_grant_ids+researchers+category_for+mesh_terms"
)
PAPER_COLS = [
    "researcher_id",
    "paper_id",
    "doi",
    "title",
    "abstract",
    "type",
    "year",
    "date",
    "times_cited",
    "journal_id",
    "journal_title",
    "research_org_ids",
    "funders",
    "supporting_grant_ids",
    "category_for",
    "mesh_terms",
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", type=Path, default=ANCHOR_CSV)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--out", type=Path, default=AGG_CSV)
    p.add_argument("--status", type=Path, default=STATUS_JSON)
    p.add_argument("--limit", type=int, default=0, help="process at most N batches (0 = all)")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    p.add_argument("--min-year", type=int, default=MIN_YEAR_DEFAULT)
    p.add_argument("--max-year", type=int, default=MAX_YEAR_DEFAULT)
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--status-every", type=int, default=5)
    return p.parse_args()


def _unique_researcher_ids(anchor_path: Path) -> list[str]:
    df = pd.read_csv(anchor_path, dtype=str, keep_default_na=False, na_values=[""])
    if "researcher_id" not in df.columns:
        raise ValueError("anchor file missing required column: researcher_id")
    rids = df["researcher_id"].dropna().astype(str).str.strip()
    rids = rids[rids != ""]
    return sorted(rids.unique().tolist())


def _safe_rid_filename(rid: str) -> str:
    return rid.replace("/", "_").replace("\\", "_") + ".csv"


def _load_done(done_path: Path) -> set[str]:
    if not done_path.exists():
        return set()
    try:
        df = pd.read_csv(done_path, dtype=str, keep_default_na=False, na_values=[""])
        return set(df["researcher_id"].dropna().astype(str).tolist())
    except Exception:
        return set()


def _append_done(done_path: Path, rids: list[str]) -> None:
    done_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame({"researcher_id": rids})
    if done_path.exists():
        try:
            cur = pd.read_csv(done_path, dtype=str, keep_default_na=False, na_values=[""])
            combo = pd.concat([cur, new_df], ignore_index=True).drop_duplicates("researcher_id")
        except Exception:
            combo = new_df
    else:
        combo = new_df
    save_csv_atomic(combo, done_path)


def _join_research_org_ids(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        out = []
        for v in val:
            if isinstance(v, dict):
                i = safe(v.get("id"))
                if i:
                    out.append(i)
            else:
                i = safe(v)
                if i:
                    out.append(i)
        return ";".join(out)
    return safe(val)


def _join_supporting_grants(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        return ";".join(safe(v) for v in val if safe(v))
    return safe(val)


def _join_funders(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        out = []
        for v in val:
            if isinstance(v, dict):
                out.append(safe(v.get("id")) or safe(v.get("name")))
            else:
                out.append(safe(v))
        return ";".join(x for x in out if x)
    return safe(val)


def _join_category_for(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        out = []
        for v in val:
            if isinstance(v, dict):
                ident = safe(v.get("id"))
                name = safe(v.get("name"))
                out.append(f"{ident}:{name}" if ident and name else (name or ident))
            else:
                out.append(safe(v))
        return ";".join(x for x in out if x)
    return safe(val)


def _join_mesh_terms(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        return ";".join(safe(v) for v in val if safe(v))
    return safe(val)


def _researcher_ids_on_paper(p: dict) -> list[str]:
    # Dimensions returns either `researchers` (array of dicts with id/first_name/last_name)
    # or it can be unavailable -- fall back to an empty list.
    out: list[str] = []
    raw = p.get("researchers")
    if isinstance(raw, list):
        for r in raw:
            if isinstance(r, dict):
                rid = safe(r.get("id"))
                if rid:
                    out.append(rid)
    return out


def _flatten(rid: str, p: dict) -> dict:
    journal = p.get("journal") or {}
    return {
        "researcher_id": rid,
        "paper_id": safe(p.get("id")),
        "doi": safe(p.get("doi")),
        "title": safe(p.get("title")),
        "abstract": safe(p.get("abstract")),
        "type": safe(p.get("type")),
        "year": safe(p.get("year")),
        "date": safe(p.get("date")),
        "times_cited": safe(p.get("times_cited")),
        "journal_id": safe(journal.get("id")) if isinstance(journal, dict) else "",
        "journal_title": safe(journal.get("title")) if isinstance(journal, dict) else "",
        "research_org_ids": _join_research_org_ids(p.get("research_orgs")),
        "funders": _join_funders(p.get("funders")),
        "supporting_grant_ids": _join_supporting_grants(p.get("supporting_grant_ids")),
        "category_for": _join_category_for(p.get("category_for")),
        "mesh_terms": _join_mesh_terms(p.get("mesh_terms")),
    }


def _fetch_batch(
    client: DimensionsClient,
    rids: list[str],
    min_year: int,
    max_year: int,
) -> tuple[dict, str]:
    """Return publications grouped by researcher ID and an error message."""
    quoted = ",".join('"' + r + '"' for r in rids)
    bucket: dict = {r: [] for r in rids}
    rid_set = set(rids)
    err = ""
    for page in range(MAX_PAGES):
        skip = page * PAGE_SIZE
        dsl = (
            f'search publications where researchers.id in [{quoted}] '
            f'and year in [{min_year}:{max_year}] '
            f'return publications[{FIELDS}] '
            f'limit {PAGE_SIZE} skip {skip}'
        )
        status, data, msg = client.query(dsl)
        if status != 200:
            err = f"HTTP {status}: {msg[:200]}"
            break
        pubs = data.get("publications") or []
        if not pubs:
            break
        for p in pubs:
            authors = _researcher_ids_on_paper(p)
            hit = [a for a in authors if a in rid_set]
            if not hit:
                # fall back: the match must be one of these rids; record under first
                hit = [rids[0]]
            for rid in hit:
                bucket[rid].append(p)
        if len(pubs) < PAGE_SIZE:
            break
    return bucket, err


def _aggregate_cache(cache_dir: Path) -> pd.DataFrame:
    frames = []
    for f in cache_dir.glob("*.csv"):
        if f.name.startswith("."):
            continue
        try:
            df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
        except Exception:
            continue
        if df.empty:
            continue
        if "error" in df.columns and df["paper_id"].fillna("").eq("").all():
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=PAPER_COLS)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    args = _parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    done_file = args.cache_dir / DONE_FILE.name

    rids = _unique_researcher_ids(args.anchor)
    done = _load_done(done_file)
    pending = [r for r in rids if r not in done]
    print(f"[did_02] unique_rids={len(rids)} done={len(done)} pending={len(pending)} batch_size={args.batch_size}")

    if not args.aggregate_only and pending:
        client = DimensionsClient.from_env()
        start = time.time()
        ok_rids = 0
        err_batches = 0
        errors: list[dict] = []
        batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
        if args.limit and args.limit > 0:
            batches = batches[: args.limit]
            print(f"[did_02] limiting to first {len(batches)} batches ({len(batches) * args.batch_size} rids max)")

        total_batches = len(batches)
        for bi, batch in enumerate(batches, 1):
            bucket, err = _fetch_batch(client, batch, args.min_year, args.max_year)
            successful_rids = set(batch) if not err else set()
            if err:
                err_batches += 1
                errors.append({"batch": bi, "size": len(batch), "error": err})
                # sub-split the batch in half and retry once to rescue long-query failures
                if len(batch) >= 2:
                    half = len(batch) // 2
                    sub_a, err_a = _fetch_batch(client, batch[:half], args.min_year, args.max_year)
                    sub_b, err_b = _fetch_batch(client, batch[half:], args.min_year, args.max_year)
                    if not err_a:
                        bucket.update(sub_a)
                        successful_rids.update(batch[:half])
                    if not err_b:
                        bucket.update(sub_b)
                        successful_rids.update(batch[half:])
                    err = err_a or err_b

            written_ok_rids: list[str] = []
            for rid in batch:
                if rid not in successful_rids:
                    # Leave unresolved failures pending for a future run.
                    continue
                papers = bucket.get(rid) or []
                target = args.cache_dir / _safe_rid_filename(rid)
                rows = [_flatten(rid, p) for p in papers]
                if rows:
                    df = pd.DataFrame(rows).drop_duplicates(subset=["paper_id"])
                    df.to_csv(target, index=False, encoding="utf-8-sig")
                else:
                    pd.DataFrame(columns=PAPER_COLS).to_csv(target, index=False, encoding="utf-8-sig")
                written_ok_rids.append(rid)
                ok_rids += 1
            if written_ok_rids:
                _append_done(done_file, written_ok_rids)

            if bi % args.status_every == 0 or bi == total_batches:
                el = time.time() - start
                rate = ok_rids / el if el > 0 else 0.0
                remaining_rids = len(pending) - ok_rids
                eta_min = (remaining_rids / rate / 60.0) if rate > 0 else -1
                status = {
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "batches_this_run": bi,
                    "total_batches_this_run": total_batches,
                    "rids_this_run": ok_rids,
                    "err_batches": err_batches,
                    "rate_rids_per_sec": round(rate, 3),
                    "eta_minutes": round(eta_min, 1) if eta_min >= 0 else None,
                    "recent_errors": errors[-3:],
                }
                save_json_atomic(status, args.status)
                print(
                    f"[did_02] batch {bi}/{total_batches} rids={ok_rids}/{len(pending)} "
                    f"rate={rate:.2f} rid/s eta_min={eta_min:.1f}"
                )

    agg = _aggregate_cache(args.cache_dir)
    agg = agg.drop(columns=[c for c in agg.columns if c == "error"], errors="ignore")
    save_csv_atomic(agg, args.out)

    summary = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_researchers_needed": len(rids),
        "cached_researchers": len(list(args.cache_dir.glob("*.csv"))) - (1 if done_file.exists() else 0),
        "publications_rows": int(len(agg)),
        "unique_papers": int(agg["paper_id"].nunique()) if "paper_id" in agg.columns else 0,
    }
    save_json_atomic(summary, args.status)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
