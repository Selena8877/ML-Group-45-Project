"""
Regenerate every result in the report with one command.

All models use the same splits (src/data_pipeline.py, seed 42), character 2-3-gram
features fitted on the training split only, hyperparameters selected on validation
Macro-F1, and the same test set + metrics (src/evaluate.py).

Run from the repository root:
    python src/run_all_models.py --rebuild-data   # full run, same as `bash reproduce.sh`
    python src/run_all_models.py                  # reuse data/processed as committed
    python src/run_all_models.py --skip-analysis  # models + main table/figure only
    python src/run_all_models.py --only naive_bayes logistic_regression

Order:
    0. data_pipeline         (only with --rebuild-data) original + keyword-masked splits
    1. naive_benchmark       majority-class baseline
    2. baseline_model        KNN (counts), original + keyword-masked text
    3. naive_bayes           Multinomial Naive Bayes (counts, alpha tuned)
    4. knn_tuned             KNN (counts|tfidf, weights, k tuned)
    5. logistic_regression   Logistic Regression (counts|tfidf, class_weight, C tuned)
    6. verify_evaluation     re-scores every model's test predictions with src/evaluate.py
    7. hyperparameter_table  selected hyperparameters per model and language
    8. main_results          main results table + figure
    9. error_analysis_best   error analysis of the best model
   10. ablation              keyword masking, features, n-grams, balancing, learning curve
   11. seed_variance         Naive Bayes validation Macro-F1 over 5 split seeds
   12. check_reproduction    compares the regenerated main table with the reported one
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
ANALYSES = [
    "error_analysis_best",
    "ablation",
    "seed_variance",
]
CHECKS = [
    "check_reproduction",
]


def run(script, *args):
    """Run one script as a module from the repo root; stop everything if it fails."""
    # `python -m src.<script>` works for every script, including ablation.py,
    # which imports `src.*` without adding the repo root to sys.path itself.
    cmd = [sys.executable, "-m", f"src.{script}", *args]
    print(f"\n{'=' * 70}\n>>> python -m src.{script} {' '.join(args)}\n{'=' * 70}", flush=True)
    start = time.perf_counter()
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nFAILED: src/{script}.py (exit code {result.returncode}). Stopping.")
    print(f"--- {script}.py finished in {time.perf_counter() - start:.1f}s", flush=True)


def main():
    all_steps = MODELS + REPORTS + ANALYSES + CHECKS
    ap = argparse.ArgumentParser(description="Regenerate all models, tables and figures.")
    ap.add_argument("--rebuild-data", action="store_true",
                    help="rebuild data/processed (original + masked) before training")
    ap.add_argument("--skip-analysis", action="store_true",
                    help="skip error analysis, ablation and seed variance")
    ap.add_argument("--only", nargs="+", choices=all_steps,
                    help="run only these scripts (in the standard order)")
    args = ap.parse_args()

    total = time.perf_counter()

    if args.rebuild_data:
        run("data_pipeline", "--masked")

    steps = all_steps
    if args.skip_analysis:
        steps = [s for s in steps if s not in ANALYSES]
    if args.only:
        steps = [s for s in steps if s in args.only]

    for script in steps:
        run(script)
    print(f"\nAll done in {time.perf_counter() - total:.1f}s. "
          f"Results are in results/ and figures/.")


if __name__ == "__main__":
    main()
