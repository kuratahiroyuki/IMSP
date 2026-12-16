# TRIPOD+AI reporting support

TRIPOD+AI is a reporting guideline, not a certification of code or a prescribed statistical method. This document maps repository support to reporting topics, rather than claiming completion of the official checklist.

| Reporting topic | Repository evidence / action required |
|---|---|
| Open science and code availability | Source code, README, dependency versions and runner provided. Authors must select license and permanent release identifier. |
| Data availability | Data excluded; authors must state access procedure, restrictions and reasons. |
| Participants and setting | Aggregate cohort flow generated. Authors must report sites, dates, eligibility, recruitment and ethics. |
| Outcome and predictors | Code documents timing, class mapping, predictor transformations. Authors must report measurement procedures, blinding and clinical rationale. |
| Sample size and missing data | Counts and post-transformation missingness generated; median imputation within training folds. Authors must justify sample size and exclusions and describe missingness in original variables. |
| Model development | Source contains preprocessing, model fitting, tuning, selection and random seeds. |
| Evaluation | Repeated nested CV, discrimination, classification and calibration metrics, bootstrap intervals and plots. Report estimates and uncertainty in manuscript. |
| Model specification | Candidate-model algorithm available; final deployable model parameters not exported. If applicable provide full specification and intended use. |
| Fairness and applicability | Not established; authors must report relevant subgroup assessments or justify their absence. |
| Clinical utility and external evaluation | Not established by this repository. Report limitations; do not claim clinical readiness. |
| Protocol, registration, funding, conflicts, patient/public involvement | Author-supplied information required. |

Reference: Collins GS et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378. doi:10.1136/bmj-2023-078378.
