"""
Check that the regenerated main results match the numbers reported in the paper.

Compares results/main_results_table.csv (written by src/main_results.py) with the
frozen copy in reproducibility/expected_main_results.csv. Every metric must agree to
within 0.001 (the table is rounded to 3 decimals). Exits with code 1 on a mismatch.

Run from the repository root:
    python -m src.check_reproduction
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REGENERATED = ROOT / "results" / "main_results_table.csv"
EXPECTED = ROOT / "reproducibility" / "expected_main_results.csv"
KEYS = ["model", "language"]
METRICS = ["accuracy", "precision", "recall", "f1", "f1_macro",
           "macro_f1_ci_lower", "macro_f1_ci_upper"]
TOLERANCE = 0.001 + 1e-9


def main():
    if not REGENERATED.exists():
        sys.exit(f"Missing {REGENERATED.relative_to(ROOT)}. Run src/main_results.py first.")

    expected = pd.read_csv(EXPECTED)
    regenerated = pd.read_csv(REGENERATED)
    merged = expected.merge(regenerated, on=KEYS, how="outer",
                            suffixes=("_expected", "_regenerated"), indicator=True)

    problems = []
    for _, row in merged.iterrows():
        name = f"{row['language']} / {row['model']}"
        if row["_merge"] != "both":
            where = "expected only" if row["_merge"] == "left_only" else "regenerated only"
            problems.append(f"{name}: row is {where}")
            continue
        for m in METRICS:
            a, b = row[f"{m}_expected"], row[f"{m}_regenerated"]
            if abs(a - b) > TOLERANCE:
                problems.append(f"{name}: {m} expected {a:.3f}, got {b:.3f}")

    n_values = len(expected) * len(METRICS)
    if problems:
        print("REPRODUCTION CHECK: FAIL")
        print("\n".join(f"  - {p}" for p in problems))
        sys.exit(1)

    pivot = regenerated.pivot(index="model", columns="language", values="f1_macro")
    print("Test Macro-F1 (regenerated):")
    print(pivot.round(3).to_string())
    print(f"\nREPRODUCTION CHECK: PASS - all {n_values} values in "
          f"{len(expected)} model x language rows match the reported main results.")


if __name__ == "__main__":
    main()
