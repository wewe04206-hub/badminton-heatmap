"""Chay tron bo kiem thu (Unit + Artifact Validation + End-to-End) va xuat JSON log."""

from __future__ import annotations

import json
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
    t0 = time.perf_counter()
    print("=== [1/3] UNIT TESTS ===")
    unit_res = run_all_unit_tests()
    for r in unit_res:
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms)" + (f" | ERR: {r['error']}" if r["error"] else ""))

    print("\n=== [2/3] ARTIFACT VALIDATION (GROUP A) ===")
    art_res = run_all_artifact_checks()
    for r in art_res:
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms)" + (f" | ERR: {r['error']}" if r["error"] else ""))

    print("\n=== [3/3] TRUE END-TO-END TESTS (GROUP B) ===")
    e2e_res = run_all_e2e_tests()
    for r in e2e_res:
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms)" + (f" | ERR: {r['error']}" if r["error"] else ""))

    all_tests = unit_res + art_res + e2e_res
    n_pass = sum(1 for t in all_tests if t["status"] == "PASS")
    n_fail = sum(1 for t in all_tests if t["status"] == "FAIL")
    overall = "PASS" if n_fail == 0 else "FAIL"

    report = {
        "overall_status": overall,
        "summary": {"total": len(all_tests), "pass": n_pass, "fail": n_fail},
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
    print(f"\n[OVERALL] {overall} | PASS={n_pass}/{len(all_tests)} | FAIL={n_fail} | time={report['total_elapsed_sec']}s")
    if n_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
