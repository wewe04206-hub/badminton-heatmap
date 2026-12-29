"""Wrapper goi truc tiep bo kiem thu day du (`run_all_tests.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all_tests import main

if __name__ == "__main__":
    main()
