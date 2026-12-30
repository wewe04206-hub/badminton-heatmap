"""Chay tron bo kiem thu (Unit + Artifact Validation + End-to-End) va xuat JSON log."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from config_utils import get_default_paths
from test_artifact_validation import run_all_artifact_checks
from test_e2e_pipeline import run_all_e2e_tests
from test_time_and_tracking import run_all_unit_tests


def main() -> None:
    parser = argparse.ArgumentParser(description="Chay tron bo kiem thu Unit + Artifact + End-to-End.")
    parser.add_argument(
        "--require-e2e",
        action="store_true",
        help="Bat buoc co du video dau vao cho E2E; neu thieu video se danh dau FAIL thay vi SKIP.",
    )
    args = parser.parse_args()
    require_e2e = bool(args.require_e2e) or (
        os.environ.get("BADMINTON_REQUIRE_E2E", "").strip().lower() in ("1", "true", "yes")
    )

    t0 = time.perf_counter()
    print("=== [1/3] UNIT TESTS ===")
    unit_res = run_all_unit_tests()
    for r in unit_res:
        note = f" | INFO: {r['error']}" if (r["status"] == "SKIP" and r["error"]) else (f" | ERR: {r['error']}" if r["error"] else "")
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms){note}")

    print("\n=== [2/3] ARTIFACT VALIDATION (GROUP A) ===")
    art_res = run_all_artifact_checks()
    for r in art_res:
        note = f" | INFO: {r['error']}" if (r["status"] == "SKIP" and r["error"]) else (f" | ERR: {r['error']}" if r["error"] else "")
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms){note}")

    print(f"\n=== [3/3] TRUE END-TO-END TESTS (GROUP B, require_e2e={require_e2e}) ===")
    e2e_res = run_all_e2e_tests(require_e2e=require_e2e)
    for r in e2e_res:
        note = f" | SKIP: {r['error']}" if (r["status"] == "SKIP" and r["error"]) else (f" | ERR: {r['error']}" if r["error"] else "")
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms){note}")

    all_tests = unit_res + art_res + e2e_res
    n_pass = sum(1 for t in all_tests if t["status"] == "PASS")
    n_fail = sum(1 for t in all_tests if t["status"] == "FAIL")
    n_skip = sum(1 for t in all_tests if t["status"] == "SKIP")
    assert n_pass + n_fail + n_skip == len(all_tests), "Trang thai test khong hop le (chi cho phep PASS/FAIL/SKIP)"

    if n_fail > 0:
        overall = "FAIL"
    elif n_pass == 0 and n_skip > 0:
        overall = "SKIP"
    else:
        overall = "PASS"

    report = {
        "overall_status": overall,
        "require_e2e": require_e2e,
        "has_skips": n_skip > 0,
        "summary": {
            "total": len(all_tests),
            "pass": n_pass,
            "fail": n_fail,
            "skip": n_skip,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
        },
        "tests": all_tests,
    }

    out_dir = get_default_paths()["outputs"] / "scenario_tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[OVERALL] {overall} | PASS={n_pass} | FAIL={n_fail} | SKIP={n_skip} "
        f"| total={len(all_tests)} | time={report['total_elapsed_sec']}s"
    )
    if n_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
