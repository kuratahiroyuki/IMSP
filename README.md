# SCI six-month AIS prediction

Research code for development and internal validation of logistic regression models predicting six-month AIS grade D versus grades A–C from two-week assessments after spinal cord injury (SCI). Not a clinical decision tool.

## Availability

All analysis programs are intended to be freely available. Clinical data and previously generated results are not included in this public-release package. Obtain the input workbook through the study's authorized data-access process; the authors must supply the applicable access conditions. No specific open-source license has been selected: the authors should choose one before publication.

## Installation

Python 3.11 is recommended (the original archive contains Python 3.11 cache files). The dependency versions below are those available in the packaging environment, not a verified record of the manuscript's original environment.

```bash
conda create -n sci22 python=3.11 pip
conda activate sci22
python -m pip install -r requirements.txt
```

## Reproduce the analyses

Place the authorized workbook in the repository directory or use an absolute path. Run from the repository directory:

```bash
bash main.sh /absolute/path/data_SCI_6m_eng.xlsx results
```

The original study runner uses 50 repetitions, three outer and three inner folds, initial seed 42 (incremented per repetition), 5,000 bootstrap samples and 10 calibration bins. A reduced run for checking installation is `N_REPEATS=2 BOOTSTRAP_SAMPLES=50 bash main.sh /absolute/path/data_SCI_6m_eng.xlsx results/check` (not for reporting study estimates).

Individual example:

```bash
python l1_l2_IMSP.py --input /absolute/path/data_SCI_6m_eng.xlsx --preselect both --out_dir results/IMPS/both --n_time 50 --n_splits 3 --random_state 42 --bootstrap_samples 5000 --calibration_bins 10
```

Use `--help` on each entry point for options. Use a fresh output directory for each analysis. The runner stops on errors. The original filename `l1_l2_IMSP.py` and output folder spelling `IMPS` are retained for compatibility.

## Input and outcome

One row per independent patient is assumed; the spreadsheet row index is used as the patient identifier for resampling. Repeated records of the same patient are not supported. The first worksheet is read. Required columns include `two week::ASIA_Impairment_Scale` and `six month::ASIA_Impairment_Scale`. Missing baseline AIS is excluded; outcomes outside A–D are excluded. AIS-only models additionally exclude invalid baseline AIS and encode A–D as 1–4. Positive outcome = D (1); negative = A/B/C (0). Grade E is not included. IMSP and TMS use the ordered baseline predictor block from `two week::Biceps_brachii_R` through `two week::AL_S4_5` after prefix stripping; the IMSP block must contain 132 numeric predictors, including ten bilateral motor pairs and sensory pairs. Do not reorder the workbook columns or insert unrelated variables within this block.

## Analysis methods

| Program | Purpose |
|---|---|
| `l1_l2_IMSP.py` | Individual motor and sensory predictors; both, left, right, mean, smaller, larger configurations. Domain-specific absolute Pearson correlation filtering (0.85), median imputation, scaling, L1 selection of three predictors and L2 logistic regression within the pipeline. |
| `l2_TMS.py` | Total motor scores: ten motor scores per side; incomplete side totals are missing. Left, right, mean, smaller and larger configurations in the runner. Combined totals require both sides. |
| `l2_AIS.py` | Baseline AIS ordinal predictor; L2 logistic regression. |
| `preselect_predictor.py` | Bilateral predictor transformations. IMSP mean/min/max can use the available side when the other is missing, unlike TMS. |
| `patient_bootstrap.py` | Patient-cluster bootstrap for repeated held-out predictions and calibration. |
| `select_predictor.py` | Extract frequently selected predictors from existing CSV output; not part of nested CV. |
| `reporting.py` | Aggregate cohort flow, predictor missingness and reproducibility metadata. |

All models use stratified nested CV, balanced class weights, and inner ROC-AUC optimization. L2 C grid: 0.1, 0.3, 1, 3, 10. IMSP L1 C grid: 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3. Preprocessing learned from data is fitted inside training folds. Class predictions use the estimator's default decision rule (probability threshold 0.5). Calibration evaluates predicted probabilities; it does not imply that probabilities have been recalibrated. Class weighting can affect calibration.

## Outputs

Each model directory contains fold and repetition results, held-out predictions, predictor selection summaries, bootstrap intervals, calibration metrics and plots. Added files: `cohort_flow.csv`, `predictor_missingness.csv` (after bilateral transformation, before imputation), and `reproducibility.json` (arguments, input and source hashes, dependency versions). Existing `run_settings.csv` is retained. Patient-level OOF CSV files and run metadata are for local use; review all outputs for disclosure risk before sharing. The `.gitignore` excludes typical data and result files but cannot protect files already tracked or manually forced into Git.

## Interpretation and limitations

Internal validation is not external validation. Bootstrap intervals resample fixed OOF predictions, preserving repetitions within each patient; they do not capture full model-refitting uncertainty. Repeated folds are not independent cohorts. The code does not establish clinical utility, subgroup fairness, transportability or prospective performance. No single final deployable model is exported. If the manuscript presents a final prediction model, its coefficients, intercept and preprocessing parameters must be provided separately. See `TRIPOD_AI.md` for remaining reporting obligations.

## Citation

Cite the associated manuscript and the TRIPOD+AI statement (Collins et al., BMJ 2024;385:e078378, doi:10.1136/bmj-2023-078378). Authors should add the manuscript citation, repository release DOI, contact and license before publication.
