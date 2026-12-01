# Milestone 6 - Results Verification

## Objective

Verify that the experimental results from previous milestones remain reproducible following the final dataset and model consolidation.

## Environment

- Python 3.12.0
- NumPy 2.5.3
- Pandas 3.0.5
- Scikit-learn 1.9.1
- Matplotlib 3.11.2
- Fresh repository clone and virtual environment

## Verification Commands

Run from the repository root:

```bash
python src/verify_evaluation.py
python src/main_results.py
python src/error_analysis_best.py
python -m src.ablation
```

## Verification Results

| Component | Status |
|---|---|
| Evaluation metrics | PASS |
| Bootstrap confidence intervals | PASS |
| Main results table and figure | PASS |
| Error analysis summary | PASS |
| Error analysis patterns | PASS |
| All 48 ablation configurations | PASS |
| Learning curve results | PASS |
| Numerical consistency | PASS |

## Main Results (Test Macro-F1)

| Model | Arabic | Chinese | Portuguese | Thai |
|---|---:|---:|---:|---:|
| Naive benchmark | 0.333 | 0.333 | 0.333 | 0.333 |
| KNN baseline | 0.838 | 0.788 | 0.558 | 0.454 |
| Tuned KNN | 0.850 | 0.838 | 0.517 | 0.454 |
| Multinomial Naive Bayes | 0.900 | 0.859 | 0.604 | 0.618 |
| Logistic Regression | 0.950 | 0.849 | 0.655 | 0.736 |

## Numerical Verification

Git comparisons confirmed that the regenerated evaluation results, main results tables, figures and error analysis matched the committed versions.

The ablation and learning curve CSV files were compared using pandas assert_frame_equal, excluding execution times and using rtol=1e-10 and atol=1e-12.

All three comparisons passed:

- ablation_log.csv: PASS
- ablation_results.csv: PASS
- learning_curve.csv: PASS

The original CSV files were restored to avoid committing unnecessary execution time changes.

## Conclusion

All evaluation results were successfully reproduced from existing model predictions, and all 48 ablation configurations were rerun successfully. No source code changes were required.

The verified results were used in the Milestone 6 report and presentation. The main model training experiments were not independently rerun during this verification.