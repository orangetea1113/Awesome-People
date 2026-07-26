"""Verify core outputs are unchanged against a baseline hash manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from project_paths import OUTPUT_DIR

TARGET_OUTPUTS = [
    "did_30_group_proportions.csv",
    "did_30_group_proportions_summary.json",
    "did_31_main_effects_table.csv",
    "did_31_main_effects_summary.json",
    "did_32_reinstated_freeze_length_weeks_table.csv",
    "did_32_reinstated_freeze_length_weeks_summary.json",
    "did_33_cancel_vs_reinstated_ztest.json",
    "did_34_topic_prepost_effects.csv",
    "did_34_topic_prepost_summary.json",
    "did_35_heterogeneity_extension_table.csv",
    "did_35_heterogeneity_extension_summary.json",
    "did_38_event_study_table.csv",
    "did_38_event_study_summary.json",
    "did_39_reinstated_path_robustness_table.csv",
    "did_39_reinstated_path_robustness_summary.json",
    "did_40_main_effects_ppml_table.csv",
    "did_40_main_effects_ppml_summary.json",
    "did_42_classification_audit_table.csv",
    "did_42_classification_audit_summary.json",
]

SCRIPT_ORDER = [
    "did_30_group_proportions.py",
    "did_31_main_effects_cancel_vs_reinstated.py",
    "did_32_reinstated_freeze_length_weeks.py",
    "did_33_cancel_vs_reinstated_ztest.py",
    "did_34_topic_prepost_portfolio.py",
    "did_35_heterogeneity_extension.py",
    "did_38_event_study_main_effects.py",
    "did_39_reinstated_path_robustness.py",
    "did_40_main_effects_ppml.py",
    "did_42_classification_audit.py",
]

MANIFEST_PATH = OUTPUT_DIR / "baseline_manifest_sha256.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to baseline sha256 manifest JSON.",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Write current hashes to manifest and exit 0.",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Do not rerun pipeline scripts before hashing.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_current_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in TARGET_OUTPUTS:
        path = OUTPUT_DIR / rel
        if not path.exists():
            raise FileNotFoundError(f"missing output file: {path}")
        hashes[rel] = sha256_file(path)
    return hashes


def run_pipeline_scripts() -> None:
    script_dir = Path(__file__).resolve().parent
    for script in SCRIPT_ORDER:
        cmd = [sys.executable, script]
        print(f"[verify] running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=script_dir, check=True)


def main() -> int:
    args = parse_args()

    if not args.skip_run:
        run_pipeline_scripts()

    current = compute_current_hashes()

    if args.write_baseline:
        payload = {
            "target_outputs": TARGET_OUTPUTS,
            "script_order": SCRIPT_ORDER,
            "hashes": current,
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[verify] wrote baseline manifest: {args.manifest}")
        return 0

    if not args.manifest.exists():
        print(f"[verify] manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    baseline = json.loads(args.manifest.read_text(encoding="utf-8"))
    baseline_hashes = baseline.get("hashes", {})

    missing_in_baseline = sorted(set(current) - set(baseline_hashes))
    missing_in_current = sorted(set(baseline_hashes) - set(current))
    changed = sorted([k for k, v in current.items() if baseline_hashes.get(k) != v])

    if not missing_in_baseline and not missing_in_current and not changed:
        print("[verify] PASS: no output hash differences.")
        return 0

    print("[verify] FAIL: output differences detected.")
    if missing_in_baseline:
        print("[verify] missing in baseline:")
        for rel in missing_in_baseline:
            print(f"  - {rel}")
    if missing_in_current:
        print("[verify] missing in current:")
        for rel in missing_in_current:
            print(f"  - {rel}")
    if changed:
        print("[verify] changed files:")
        for rel in changed:
            print(f"  - {rel}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
