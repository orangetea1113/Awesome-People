"""Backfill Dimensions FOR categories and MeSH terms with checkpoints.

The done checkpoint records every attempted batch, including API-error
batches. The lookup checkpoint stores the returned category and MeSH fields.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

from dimensions_common import DimensionsClient, safe, save_json_atomic
from project_paths import OUTPUT_DIR

IN_CSV = OUTPUT_DIR / "did_publications_with_abstract.csv"
OUT_CSV = OUTPUT_DIR / "did_publications_with_abstract_and_category.csv"
STATUS_JSON = OUTPUT_DIR / "did_publications_category_enrich_status.json"
CHECKPOINT_LOOKUP_CSV = OUTPUT_DIR / "did_publications_category_lookup_checkpoint.csv"
CHECKPOINT_DONE_CSV = OUTPUT_DIR / "did_publications_category_done_ids.csv"

DEFAULT_BATCH_SIZE = 150
PAPER_ID_COL = "paper_id"
CATEGORY_COL = "category_for"
CATEGORY_4_COL = "category_for_4digit"
MESH_COL = "mesh_terms"
CATEGORY_COLS = [CATEGORY_COL, CATEGORY_4_COL, MESH_COL]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--in-csv", type=Path, default=IN_CSV)
    p.add_argument("--out-csv", type=Path, default=OUT_CSV)
    p.add_argument("--status", type=Path, default=STATUS_JSON)
    p.add_argument("--checkpoint-lookup", type=Path, default=CHECKPOINT_LOOKUP_CSV)
    p.add_argument("--checkpoint-done", type=Path, default=CHECKPOINT_DONE_CSV)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--limit-papers", type=int, default=0, help="for pilot runs; 0=all missing categories")
    p.add_argument("--status-every", type=int, default=10)
    p.add_argument("--rebuild-only", action="store_true", help="skip API querying; rebuild output from checkpoint")
    return p.parse_args()


def _category_for_to_strings(val) -> tuple[str, str]:
    """Return (category_for_raw, category_for_4digit_codes)."""
    if not val:
        return ("", "")
    parts: list[str] = []
    codes: list[str] = []
    if isinstance(val, list):
        for v in val:
            if isinstance(v, dict):
                ident = safe(v.get("id"))
                name = safe(v.get("name"))
                label = f"{ident}:{name}" if ident and name else (name or ident)
                if label:
                    parts.append(label)
                m = re.search(r"\b(\d{4})\b", name)
                if m:
                    codes.append(m.group(1))
            else:
                s = safe(v)
                if s:
                    parts.append(s)
                    m = re.search(r"\b(\d{4})\b", s)
                    if m:
                        codes.append(m.group(1))
    else:
        s = safe(val)
        if s:
            parts.append(s)
            m = re.search(r"\b(\d{4})\b", s)
            if m:
                codes.append(m.group(1))
    # unique preserve order
    unique_codes = list(dict.fromkeys(codes))
    return (";".join(parts), ";".join(unique_codes))


def _mesh_to_string(val) -> str:
    if not val:
        return ""
    if isinstance(val, list):
        return ";".join(safe(v) for v in val if safe(v))
    return safe(val)


def fetch_categories_for_ids(
    client: DimensionsClient,
    paper_ids: list[str],
) -> tuple[dict[str, dict[str, str]], str]:
    """Return category fields keyed by publication ID and an error message."""
    if not paper_ids:
        return {}, ""
    quoted = ",".join('"' + pid + '"' for pid in paper_ids)
    dsl = (
        f"search publications where id in [{quoted}] "
        f"return publications[id+category_for+mesh_terms] limit {len(paper_ids)}"
    )
    status, data, msg = client.query(dsl)
    if status != 200:
        return {}, f"HTTP {status}: {msg[:200]}"
    pubs = data.get("publications") or []
    out: dict[str, dict[str, str]] = {}
    for p in pubs:
        pid = safe(p.get("id"))
        if not pid:
            continue
        raw, c4 = _category_for_to_strings(p.get("category_for"))
        out[pid] = {
            "category_for": raw,
            "category_for_4digit": c4,
            "mesh_terms": _mesh_to_string(p.get("mesh_terms")),
        }
    return out, ""


def _load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, dtype=str, low_memory=False)
    except Exception:
        return set()
    if "paper_id" not in df.columns:
        return set()
    return set(df["paper_id"].fillna("").astype(str).str.strip().tolist()) - {""}


def _append_done_ids(path: Path, paper_ids: list[str]) -> None:
    if not paper_ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"paper_id": paper_ids})
    header = not path.exists()
    df.to_csv(path, index=False, encoding="utf-8-sig", mode="a", header=header)


def _append_lookup(path: Path, mapping: dict[str, dict[str, str]]) -> None:
    if not mapping:
        return
    rows = []
    for pid, vals in mapping.items():
        rows.append(
            {
                "paper_id": pid,
                "category_for": vals.get("category_for", ""),
                "category_for_4digit": vals.get("category_for_4digit", ""),
                "mesh_terms": vals.get("mesh_terms", ""),
            }
        )
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, index=False, encoding="utf-8-sig", mode="a", header=header)


def _load_lookup(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, low_memory=False)
    needed = {"paper_id", "category_for", "category_for_4digit", "mesh_terms"}
    for c in needed:
        if c not in df.columns:
            df[c] = ""
    for c in needed:
        df[c] = df[c].fillna("").astype(str)
    df["paper_id"] = df["paper_id"].str.strip()
    df = df[df["paper_id"] != ""].drop_duplicates("paper_id", keep="last")
    out: dict[str, dict[str, str]] = {}
    for r in df.to_dict("records"):
        out[r["paper_id"]] = {
            "category_for": r.get("category_for", ""),
            "category_for_4digit": r.get("category_for_4digit", ""),
            "mesh_terms": r.get("mesh_terms", ""),
        }
    return out


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.in_csv, dtype=str, low_memory=False)
    if PAPER_ID_COL not in df.columns:
        print("[did_02c] missing paper_id column", file=sys.stderr)
        return 2
    for c in CATEGORY_COLS:
        if c not in df.columns:
            df[c] = ""
    df[PAPER_ID_COL] = df[PAPER_ID_COL].fillna("").astype(str).str.strip()
    for c in CATEGORY_COLS:
        df[c] = df[c].fillna("").astype(str)

    missing_mask = df[PAPER_ID_COL].ne("") & df[CATEGORY_COL].str.strip().eq("")
    base_target_ids = sorted(df.loc[missing_mask, PAPER_ID_COL].drop_duplicates().tolist())
    done_ids = _load_done_ids(args.checkpoint_done)
    target_ids = [pid for pid in base_target_ids if pid not in done_ids]
    if args.limit_papers and args.limit_papers > 0:
        target_ids = target_ids[: args.limit_papers]

    print(
        f"[did_02c] rows={len(df)} unique_missing_category_before={len(base_target_ids)} "
        f"already_done={len(done_ids)} pending={len(target_ids)} batch_size={args.batch_size}"
    )

    if args.rebuild_only or not target_ids:
        lookup = _load_lookup(args.checkpoint_lookup)
        mask = df[PAPER_ID_COL].isin(lookup.keys()) & df[CATEGORY_COL].str.strip().eq("")
        if mask.any():
            df.loc[mask, CATEGORY_COL] = df.loc[mask, PAPER_ID_COL].map(lambda x: lookup.get(x, {}).get(CATEGORY_COL, ""))
            df.loc[mask, CATEGORY_4_COL] = df.loc[mask, PAPER_ID_COL].map(
                lambda x: lookup.get(x, {}).get("category_for_4digit", "")
            )
            df.loc[mask, MESH_COL] = df.loc[mask, PAPER_ID_COL].map(lambda x: lookup.get(x, {}).get(MESH_COL, ""))
        df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        save_json_atomic(
            {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rows": int(len(df)),
                "unique_missing_category_before": int(len(base_target_ids)),
                "done_ids_loaded": int(len(done_ids)),
                "lookup_rows_loaded": int(len(lookup)),
                "missing_after": int((df[PAPER_ID_COL].ne("") & df[CATEGORY_COL].str.strip().eq("")).sum()),
                "out_csv": str(args.out_csv),
                "mode": "rebuild_only" if args.rebuild_only else "nothing_pending",
            },
            args.status,
        )
        print(f"[did_02c] {'rebuild-only complete' if args.rebuild_only else 'nothing pending -> rebuilt from checkpoint'}")
        return 0

    client = DimensionsClient.from_env()
    errors: list[dict] = []
    resolved_count = 0
    batches = [target_ids[i : i + args.batch_size] for i in range(0, len(target_ids), args.batch_size)]
    t0 = time.time()

    for i, batch in enumerate(batches, 1):
        try:
            mp, err = fetch_categories_for_ids(client, batch)
            resolved_count += len(mp)
            _append_lookup(args.checkpoint_lookup, mp)
            _append_done_ids(args.checkpoint_done, batch)
            if err:
                errors.append({"batch": i, "error": err, "batch_size": len(batch)})
        except Exception as exc:
            errors.append({"batch": i, "error": f"exception: {exc}", "batch_size": len(batch)})
            status = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "batches_done": i,
                "batches_total": len(batches),
                "queried_paper_ids": int((i - 1) * args.batch_size),
                "resolved_paper_ids": int(resolved_count),
                "fatal_error": str(exc),
                "errors_recent": errors[-3:],
                "checkpoint_lookup": str(args.checkpoint_lookup),
                "checkpoint_done": str(args.checkpoint_done),
            }
            save_json_atomic(status, args.status)
            print(json.dumps(status, indent=2, ensure_ascii=False), file=sys.stderr)
            return 3

        if i % args.status_every == 0 or i == len(batches):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            status = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "batches_done": i,
                "batches_total": len(batches),
                "queried_paper_ids": int(i * args.batch_size if i < len(batches) else len(target_ids)),
                "resolved_paper_ids": int(resolved_count),
                "batch_rate_per_sec": round(rate, 3),
                "errors_recent": errors[-3:],
                "checkpoint_lookup": str(args.checkpoint_lookup),
                "checkpoint_done": str(args.checkpoint_done),
            }
            save_json_atomic(status, args.status)
            print(f"[did_02c] batch {i}/{len(batches)} resolved={resolved_count} errors={len(errors)}")

    lookup = _load_lookup(args.checkpoint_lookup)
    mask = df[PAPER_ID_COL].isin(lookup.keys()) & df[CATEGORY_COL].str.strip().eq("")
    if mask.any():
        df.loc[mask, CATEGORY_COL] = df.loc[mask, PAPER_ID_COL].map(lambda x: lookup.get(x, {}).get(CATEGORY_COL, ""))
        df.loc[mask, CATEGORY_4_COL] = df.loc[mask, PAPER_ID_COL].map(
            lambda x: lookup.get(x, {}).get("category_for_4digit", "")
        )
        df.loc[mask, MESH_COL] = df.loc[mask, PAPER_ID_COL].map(lambda x: lookup.get(x, {}).get(MESH_COL, ""))
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    final = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": int(len(df)),
        "unique_missing_category_before": int(len(base_target_ids)),
        "already_done_before_run": int(len(done_ids)),
        "queried_unique_paper_ids_this_run": int(len(target_ids)),
        "resolved_unique_paper_ids_this_run": int(resolved_count),
        "resolved_unique_paper_ids_total_checkpoint": int(len(lookup)),
        "missing_after": int((df[PAPER_ID_COL].ne("") & df[CATEGORY_COL].str.strip().eq("")).sum()),
        "error_batches": int(len(errors)),
        "errors_sample": errors[:5],
        "out_csv": str(args.out_csv),
        "checkpoint_lookup": str(args.checkpoint_lookup),
        "checkpoint_done": str(args.checkpoint_done),
    }
    save_json_atomic(final, args.status)
    print(f"[did_02c] wrote {args.out_csv}")
    print(json.dumps(final, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

