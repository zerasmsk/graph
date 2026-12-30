#!/usr/bin/env python3
"""Generate a complete 270-case synthetic RCAEval RE2 fixture dataset for pipeline testing."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easrca.data.loader import discover_and_load_re2_cases
from easrca.data.synthetic import generate_synthetic_re2_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate miniature 270-case RE2 benchmark.")
    parser.add_argument("--output-dir", type=str, default="data/synthetic_re2")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out = generate_synthetic_re2_dataset(args.output_dir, seed=args.seed)
    cases = discover_and_load_re2_cases(out)
    counts = {}
    for c in cases:
        counts[c.system] = counts.get(c.system, 0) + 1
    print(f"Generated {len(cases)} synthetic RE2 cases at {out}: {counts}")


if __name__ == "__main__":
    main()
