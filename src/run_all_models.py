"""
Run every model and the shared evaluation with one command.

All models use the same splits (src/data_pipeline.py, seed 42), character 2-3-gram
features fitted on the training split only, hyperparameters selected on validation
Macro-F1, and the same test set + metrics (src/evaluate.py).

Run from the repository root:
    python src/run_all_models.py                  # run everything
    python src/run_all_models.py --rebuild-data   # rebuild data/processed first
    python src/run_all_models.py --only naive_bayes logistic_regression

Order:
    1. naive_benchmark       majority-class baseline
    2. baseline_model        KNN (counts), original + keyword-masked text
    3. naive_bayes           Multinomial Naive Bayes (counts, alpha tuned)
    4. knn_tuned             KNN (counts|tfidf, weights, k tuned)
    5. logistic_regression   Logistic Regression (counts|tfidf, class_weight, C tuned)
    6. verify_evaluation     re-scores every model's test predictions with src/evaluate.py
    7. hyperparameter_table  selected hyperparameters per model and language
    8. main_results          main results table + figure
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = [
    "naive_benchmark",
    "baseline_model",
    "naive_bayes",
    "knn_tuned",
    "logistic_regression",
]
REPORTS = [
    "verify_evaluation",
    "hyperparameter_table",
    "main_results",
]


def run(script, *args):
    """Run one script from the repo root; stop everything if it fails."""
    cmd = [sys.executable, str(ROOT / "src" / f"{script}.py"), *args]
    print(f"\n{'=' * 70}\n>>> {' '.join(cmd[1:])}\n{'=' * 70}", flush=True)
    start = time.perf_counter()
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nFAILED: {script}.py (exit code {result.returncode}). Stopping.")
    print(f"--- {script}.py finished in {time.perf_counter() - start:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run all models and the shared evaluation.")
    ap.add_argument("--rebuild-data", action="store_true",
                    help="rebuild data/processed (original + masked) before training")
    ap.add_argument("--only", nargs="+", choices=MODELS + REPORTS,
                    help="run only these scripts (in the standard order)")
    args = ap.parse_args()

    if args.rebuild_data:
        run("data_pipeline", "--masked")

    steps = MODELS + REPORTS
    if args.only:
        steps = [s for s in steps if s in args.only]

    total = time.perf_counter()
    for script in steps:
        run(script)
    print(f"\nAll done in {time.perf_counter() - total:.1f}s. Results are in results/.")


if __name__ == "__main__":
    main()
