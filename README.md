# Multilingual Detection of At-Risk Social Media Posts (ML Group 45)
 
## 1. Project Summary
 
We classify social media posts as **at risk** (1) or **not at risk** (0) in four languages: depression for **Arabic** and **Chinese**, suicidal ideation for **Portuguese** and **Thai**. We compare a naive majority-class benchmark, a course-level KNN baseline, a tuned KNN, Multinomial Naive Bayes and Logistic Regression. All of them use the same leakage-safe splits, character 2-3-gram features and validation-based tuning. **Logistic Regression is the best model overall** (mean test Macro-F1 across the four languages 0.797, vs. 0.333 for the naive benchmark and 0.66 for the KNN baseline): it scores 0.950 on Arabic, 0.849 on Chinese, 0.655 on Portuguese and 0.736 on Thai. Multinomial Naive Bayes is slightly ahead on Chinese (0.859).
 
## 2. Environment Setup
 
| | |
|---|---|
| Python | 3.12 (also tested on 3.13) |
| OS / hardware tested | Linux (Ubuntu, 2 CPU cores) and a Windows laptop; no GPU needed |
| Packages | pinned in `requirements.txt` (numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2) |
 
```bash
git clone https://github.com/Selena8877/ML-Group-45-Project.git
cd ML-Group-45-Project
 
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
 
On Windows PowerShell, if activating the environment is blocked, skip activation and call the environment's Python directly:
 
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/run_all_models.py --rebuild-data
```
 
## 3. Data Setup
 
**No download is needed to reproduce the results.** The cleaned Milestone 2 data for each language is committed in `arabic/`, `chinese/`, `portuguese/` and `thai/`, and `src/data_pipeline.py` builds the train/validation/test splits from it (this runs automatically as the first step of `reproduce.sh`).
 
| Language | Label 1 means | Dataset (source) | License | Raw file |
|---|---|---|---|---|
| Arabic | depression | **Depression Corpus of Arabic Tweets** (Arabic_Dep_tweets_10,000), Nassar, Helmy & Ramadan, 2022, Harvard Dataverse: https://doi.org/10.7910/DVN/YHMYEQ | CC0 1.0 (public domain) | `Arabic_Depression_10.000_Tweets.xlsx` (in repo) |
| Chinese | depressed user | **SWDD (Sina Weibo Depression Dataset)**, 2023: https://github.com/ethan-nicholas-tsai/SWDD | MIT | not in repo (4.5 GB); [Google Drive copy](https://drive.google.com/file/d/1qzBOE3nSLeNWsOLge7jp0X2NJbbZPUvD/view?usp=sharing), JSON Lines (`depressed.jsonl`, `control.jsonl`) |
| Portuguese | suicidal ideation | **Dataset of suicidal ideation texts in Brazilian Portuguese (Boamente System)**, Teles et al., 2023, Zenodo: https://doi.org/10.5281/zenodo.10070747 (3,788 tweets: 1,097 positive, 2,691 negative) | CC BY 4.0 | `dataset_ideacao (3).csv` (in repo); [Google Drive copy](https://drive.google.com/file/d/1oAhDScpJXCpgHDfVVPzhz59HA-pbPGe9/view?usp=sharing) |
| Thai | suicidal ideation | **SIED-Thai** (Boonyarat, Liew & Chang, 2024): https://github.com/nlptmu/Thai-NLP-for-Suicide-Detection | no explicit license in the official repository | `SIED-Thai.csv` (in repo) |
 
The datasets contain sensitive mental-health content and are used for research only. Each language folder's `README.md` documents its cleaning steps. `data/README.md` documents the split pipeline (test-post removal, normalization, de-duplication, Chinese user-level split and down-sampling, leakage checks).
 
The Milestone 2 cleaning notebooks (`<language>/<language>_cleaning.ipynb`) are **not** needed for reproduction. They were run in Google Colab and also need `jieba`, `pythainlp` and `openpyxl`.
 
## 4. Main Result Regeneration
 
One command regenerates every table and figure in the report:
 
```bash
bash reproduce.sh
# Windows without bash:
python src/run_all_models.py --rebuild-data
```
 
- **What it does:** rebuilds `data/processed/`, trains and tunes all five models, re-scores every model's test predictions with the shared evaluation code (`src/evaluate.py`, 2,000-sample stratified bootstrap 95% CIs), writes the main table and figure, runs the error analysis, ablations and seed-variance experiment, and finally checks the regenerated main table against the reported numbers (`src/check_reproduction.py`).
- **Random seeds:** fixed at 42 everywhere (data splits, Chinese down-sampling, Logistic Regression, bootstrap). The seed-variance experiment uses seeds 42-46.
- **Expected runtime:** about 7 to 15 minutes on a standard CPU (about 6.5 minutes on a 2-core Linux machine and about 14 minutes on a Windows laptop). The slowest step is `verify_evaluation` (bootstrap CIs).
- **Faster options:** `python src/run_all_models.py --skip-analysis` (models + main table/figure only), or `--only main_results check_reproduction` to redraw the table and figure from the saved predictions in a few seconds.
 
| Output | Path |
|---|---|
| **Main results table** (Macro-F1 with 95% CI, all metrics) | `results/main_results_table.md`, `results/main_results_table.csv` |
| **Main results figure** | `results/main_results_figure.png` |
| Selected hyperparameters per model and language | `results/hyperparameter_table.md` |
| All test metrics + CIs (incl. keyword-masked KNN) | `results/shared_evaluation_results.csv` |
| Per-post test predictions | `results/<model>_predictions.csv` |
| Error analysis of the best model | `results/best_model_error_{summary,patterns,examples}.csv` |
| Ablations and learning curve | `results/ablation_results.csv`, `results/learning_curve.csv`, `figures/ablation_comparison.png`, `figures/learning_curve.png` |
| Seed variance (Naive Bayes, 5 seeds) | `results/naive_bayes_seed_summary.csv` |
| Reported numbers used by the final check | `reproducibility/expected_main_results.csv` |
 
Individual steps can be run on their own from the repository root with `python -m src.<script>` (for example `python -m src.logistic_regression`).
 
## 5. Expected Output
 
The run should end with:
 
```text
Test Macro-F1 (regenerated):
language                 Arabic  Chinese  Portuguese   Thai
model
KNN (CountVectorizer)     0.838    0.788       0.558  0.454
KNN (tuned)               0.850    0.838       0.517  0.454
Logistic Regression       0.950    0.849       0.655  0.736
Multinomial Naive Bayes   0.900    0.859       0.604  0.618
Naive (majority class)    0.333    0.333       0.333  0.333
 
REPRODUCTION CHECK: PASS - all 140 values in 20 model x language rows match the reported main results.
```
 
Test-set 95% CIs for Logistic Regression: Arabic [0.910, 0.990], Chinese [0.777, 0.910], Portuguese [0.563, 0.743], Thai [0.644, 0.815].
 
**Known harmless differences after a rerun:** `git diff` will show changes in timing columns (`fit_predict_seconds`, `runtime_seconds`), the Python patch version in `naive_benchmark_run_info.json`, and PNG file bytes (the images are pixel-identical). On a different machine, a few **non-selected** validation configurations can also shift by up to ~0.006 Macro-F1: Chinese KNN on raw counts (ties between equally distant neighbours) and Logistic Regression with very large C on raw counts (solver convergence). None of these configurations is selected, so the chosen hyperparameters, test predictions and every number in the main table are unaffected.
 
## Repository Layout
 
```text
reproduce.sh                 one-command regeneration
requirements.txt             pinned dependencies
src/
  data_pipeline.py           leakage-safe train/val/test splits (+ keyword-masked copies)
  evaluate.py                shared metrics and bootstrap confidence intervals
  tuning.py                  shared grid search used by tuned KNN and Logistic Regression
  naive_benchmark.py         majority-class benchmark
  baseline_model.py          course-level KNN baseline (original + masked text)
  naive_bayes.py, knn_tuned.py, logistic_regression.py
  verify_evaluation.py       re-scores all saved predictions with the same metrics
  hyperparameter_table.py, main_results.py
  error_analysis_best.py, ablation.py, seed_variance.py
  check_reproduction.py      compares regenerated vs. reported main results
  run_all_models.py          runs everything in order
  error_analysis.py, error_examples.py, model_comparison.py   earlier (Milestone 4) analyses, not part of the final report
data/processed/              generated splits (committed; rebuilt by reproduce.sh)
arabic/ chinese/ portuguese/ thai/   cleaned Milestone 2 data, cleaning notebooks, per-language READMEs
results/, figures/           all generated tables and figures
reproducibility/             reported main results used by the final check
DATA_VERIFICATION.md, RESULTS_VERIFICATION.md, EXPERIMENT_LOG_PERSON*.md   Milestone 6 verification logs
```
 