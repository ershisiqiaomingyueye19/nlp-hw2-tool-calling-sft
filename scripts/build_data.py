#!/usr/bin/env python
"""薄封装：python scripts/build_data.py --out-dir data/versions"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tool_sft.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["build-data", *sys.argv[1:]]))
