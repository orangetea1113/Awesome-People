"""Backfill publication abstracts from Dimensions with resumable checkpoints.

The done checkpoint records every attempted batch, including API-error
batches. The lookup checkpoint stores only non-empty abstracts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from dimensions_common import DimensionsClient, safe, save_json_atomic
from project_paths import OUTPUT_DIR

IN_CSV = OUTPUT_DIR / "did_publications.csv"
OUT_CSV = OUTPUT_DIR / "did_publications_with_abstract.csv"
STATUS_JSON = OUTPUT_DIR / "did_publications_abstract_enrich_status.json"
CHECKPOINT_LOOKUP_CSV = OUTPUT_DIR / "did_publications_abstract_lookup_checkpoint.csv"
CHECKPOINT_DONE_CSV = OUTPUT_DIR / "did_publications_abstract_done_ids.csv"

DEFAULT_BATCH_SIZE = 150
REQUIRED_INPUT_COL = "paper_id"
ABSTRACT_COL = "abstract"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--in-csv", type=Path, default=IN_CSV)
    p.add_argument("--out-csv", type=Path, default=OUT_CSV)
    p.add_argument("--status", type=Path, default=STATUS_JSON)
    p.add_argument("--checkpoint-lookup", type=Path, default=CHECKPOINT_LOOKUP_CSV)
    p.add_argument("--checkpoint-done", type=Path, default=CHECKPOINT_DONE_CSV)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--limit-papers", type=int, default=0, help="for pilot runs; 0=all missing abstracts")
    p.add_argument("--status-every", type=int, default=10)
    p.add_argument("--rebuild-only", action="store_true", help="skip querying API; rebuild out-csv from checkpoint")
    return p.parse_args()


def fetch_abstracts_for_ids(client: DimensionsClient, paper_ids: list[str]) -> tuple[dict[str, str], str]:
    """Return abstract text keyed by publication ID and an error message."""
    if not paper_ids:
        return {}, ""
    quoted = ",".join('"' + pid + '"' for pid in paper_ids)
    dsl = (
        f"search publications where id in [{quoted}] "
        f"return publications[id+abstract] limit {len(paper_ids)}"
    )
    status, data, msg = client.query(dsl)
    if status != 200:
        return {}, f"HTTP {status}: {msg[:200]}"
    pubs = data.get("publications") or []
    out: dict[str, str] = {}
    for p in pubs:
        pid = safe(p.get("id"))
        if pid:
            out[pid] = safe(p.get("abstract"))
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


def _append_lookup(path: Path, mapping: dict[str, str]) -> None:
    if not mapping:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"paper_id": k, "abstract": v} for k, v in mapping.items() if k and (v or "").strip()]
    if not rows:
        return
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, index=False, encoding="utf-8-sig", mode="a", header=header)


def _load_lookup_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, low_memory=False)
    if "paper_id" not in df.columns or "abstract" not in df.columns:
        return {}
    df["paper_id"] = df["paper_id"].fillna("").astype(str).str.strip()
    df["abstract"] = df["abstract"].fillna("").astype(str)
    df = df[df["paper_id"] != ""].drop_duplicates(subset=["paper_id"], keep="last")
    return dict(zip(df["paper_id"], df["abstract"]))


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.in_csv, dtype=str, low_memory=False)
    if REQUIRED_INPUT_COL not in df.columns:
        print("[did_02b] missing paper_id column", file=sys.stderr)
        return 2
    if ABSTRACT_COL not in df.columns:
        df[ABSTRACT_COL] = ""

    df[REQUIRED_INPUT_COL] = df[REQUIRED_INPUT_COL].fillna("").astype(str).str.strip()
    df[ABSTRACT_COL] = df[ABSTRACT_COL].fillna("").astype(str)

    missing_mask = df[REQUIRED_INPUT_COL].ne("") & df[ABSTRACT_COL].str.strip().eq("")
    base_target_ids = sorted(df.loc[missing_mask, REQUIRED_INPUT_COL].drop_duplicates().tolist())
    done_ids = _load_done_ids(args.checkpoint_done)
    target_ids = [pid for pid in base_target_ids if pid not in done_ids]

    if args.limit_papers and args.limit_papers > 0:
        target_ids = target_ids[: args.limit_papers]

    print(
        f"[did_02b] rows={len(df)} unique_missing_paper_ids={len(base_target_ids)} "
        f"already_done={len(done_ids)} pending={len(target_ids)} batch_size={args.batch_size}"
    )

    if args.rebuild_only or not target_ids:
        lookup_map = _load_lookup_map(args.checkpoint_lookup)
        use_mask = df[REQUIRED_INPUT_COL].isin(lookup_map.keys()) & df[ABSTRACT_COL].str.strip().eq("")
        df.loc[use_mask, ABSTRACT_COL] = df.loc[use_mask, REQUIRED_INPUT_COL].map(lookup_map).fillna("")
        df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        save_json_atomic(
            {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rows": int(len(df)),
                "unique_missing_before": int(len(base_target_ids)),
                "done_ids_loaded": int(len(done_ids)),
                "lookup_rows_loaded": int(len(lookup_map)),
                "missing_after": int((df[REQUIRED_INPUT_COL].ne("") & df[ABSTRACT_COL].str.strip().eq("")).sum()),
                "out_csv": str(args.out_csv),
                "mode": "rebuild_only" if args.rebuild_only else "nothing_pending",
            },
            args.status,
        )
        if args.rebuild_only:
            print(f"[did_02b] rebuild-only complete -> {args.out_csv}")
        else:
            print(f"[did_02b] nothing pending -> rebuilt from checkpoint -> {args.out_csv}")
        return 0

    client = DimensionsClient.from_env()
    resolved_count = 0
    errors: list[dict] = []
    batches = [target_ids[i : i + args.batch_size] for i in range(0, len(target_ids), args.batch_size)]

    t0 = time.time()
    for i, batch in enumerate(batches, 1):
        try:
            mp, err = fetch_abstracts_for_ids(client, batch)
            resolved_count += len(mp)
            _append_lookup(args.checkpoint_lookup, mp)
            _append_done_ids(args.checkpoint_done, batch)
            if err:
                errors.append({"batch": i, "error": err, "batch_size": len(batch)})
        except Exception as exc:
            errors.append({"batch": i, "error": f"exception: {exc}", "batch_size": len(batch)})
            # Break so we can still write a status artifact for debugging.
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
            print(f"[did_02b] batch {i}/{len(batches)} resolved={resolved_count} errors={len(errors)}")

    lookup_map = _load_lookup_map(args.checkpoint_lookup)
    use_mask = df[REQUIRED_INPUT_COL].isin(lookup_map.keys()) & df[ABSTRACT_COL].str.strip().eq("")
    df.loc[use_mask, ABSTRACT_COL] = df.loc[use_mask, REQUIRED_INPUT_COL].map(lookup_map).fillna("")

    missing_after = int((df[REQUIRED_INPUT_COL].ne("") & df[ABSTRACT_COL].str.strip().eq("")).sum())
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    final = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": int(len(df)),
        "unique_missing_before": int(len(base_target_ids)),
        "already_done_before_run": int(len(done_ids)),
        "queried_unique_paper_ids_this_run": int(len(target_ids)),
        "resolved_unique_paper_ids_this_run": int(resolved_count),
        "resolved_unique_paper_ids_total_checkpoint": int(len(lookup_map)),
        "missing_after": missing_after,
        "error_batches": int(len(errors)),
        "errors_sample": errors[:5],
        "out_csv": str(args.out_csv),
        "checkpoint_lookup": str(args.checkpoint_lookup),
        "checkpoint_done": str(args.checkpoint_done),
    }
    save_json_atomic(final, args.status)

    print(f"[did_02b] wrote {args.out_csv}")
    print(json.dumps(final, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

