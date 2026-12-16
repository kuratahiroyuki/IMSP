"""SCI prognostic model development and internal validation. See README.md."""
from reporting import report_run
from patient_bootstrap import summarize, curve_bootstrap
import re
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss
from scipy.special import logit
import statsmodels.api as sm
import warnings
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
)

def preselect_motor_totals(X, method):
    """Aggregate ten motor scores per side before bilateral preselection.

    An incomplete side total is missing, not a partial sum; the CV pipeline
    imputes missing totals using training-fold medians.
    """
    motor = [c for c in X.columns if not re.match(r"^(TR|TL|AR|AL)_", str(c))]
    left = [c for c in motor if c.endswith("_L")]
    right = [c for c in motor if c.endswith("_R")]
    if len(left) != 10 or len(right) != 10 or set(c[:-2] for c in left) != set(c[:-2] for c in right):
        raise ValueError(f"Expected ten matched motor pairs; left={left}, right={right}")
    totals = pd.DataFrame({"Motor_total_L": X[left].sum(axis=1, min_count=10),
                           "Motor_total_R": X[right].sum(axis=1, min_count=10)}, index=X.index)
    if method == "both":
        return totals
    if method in ("left", "right"):
        return totals[["Motor_total_L" if method == "left" else "Motor_total_R"]].copy()
    if method in ("mean", "smaller", "larger"):
        operation = {"mean": "mean", "smaller": "min", "larger": "max"}[method]
        return getattr(totals, operation)(axis=1, skipna=False).to_frame(f"Motor_total_{method}")
    raise ValueError(f"Unknown preselection method: {method}")


def read_dataset(file_path):
    """Filter missing baseline ASIA values and simplify two-week prefixes."""
    df = pd.read_excel(file_path)
    df.columns = df.columns.astype(str).str.strip()

    baseline_col = "two week::ASIA_Impairment_Scale"
    target = "six month::ASIA_Impairment_Scale"
    for col in (baseline_col, target):
        if col not in df.columns:
            raise KeyError(f'Column "{col}" was not found in {file_path}.')

    n_before = len(df)
    print("Patients before baseline filtering:", n_before)
    print("Two-week ASIA values:", df[baseline_col].value_counts(dropna=False).to_dict())
    print("Six-month ASIA values before filtering:", df[target].value_counts(dropna=False).to_dict())
    baseline = df[baseline_col]
    missing = baseline.isna() | baseline.astype("string").str.strip().eq("").fillna(False)
    df = df.loc[~missing].drop(columns=[baseline_col])
    print("Patients excluded due to missing two-week ASIA:", n_before - len(df))

    if df.empty:
        raise ValueError("No patients remain after excluding missing two-week ASIA values. Check the input spreadsheet and baseline column.")

    # Strip only the baseline prefix; retain the six-month outcome name.
    df.columns = df.columns.str.replace(r"^two week::", "", regex=True).str.strip()
    duplicated = df.columns[df.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Duplicate column names after renaming: {duplicated}")

    print("DataFrame shape:", df.shape)
    print("Number of patients:", len(df))
    print("\nOriginal ASIA class frequency:")
    print(df[target].value_counts(dropna=False))
    return df


def prep_dataset(df):
    """Create X and the binary y outcome."""
    target = "six month::ASIA_Impairment_Scale"

    # Classes A, B, C -> 0; class D -> 1.
    raw = df[target]
    normalized = raw.astype("string").str.strip().str.upper()
    y = normalized.map({"A": 0, "B": 0, "C": 0, "D": 1})
    print("Six-month ASIA raw values:", raw.value_counts(dropna=False).to_dict())
    print("Patients excluded due to invalid or missing outcome:", int(y.isna().sum()))
    if not y.notna().any():
        raise ValueError("No valid six-month ASIA outcomes (alphabetical classes A-D). "
                         f"Observed values: {raw.value_counts(dropna=False).to_dict()}. "
                         "Verify the outcome coding before changing the class mapping.")
    if y.dropna().nunique() < 2:
        raise ValueError(f"Both binary classes are required; observed counts: {y.value_counts().to_dict()}")

    # Predictors: all consecutive variables from Biceps brachii_R to AL_S4_5.
    start_col = "Biceps_brachii_R"
    end_col = "AL_S4_5"

    if start_col not in df.columns:
        raise KeyError(f'Column "{start_col}" was not found.')
    if end_col not in df.columns:
        raise KeyError(f'Column "{end_col}" was not found.')

    # Use integer positions so slicing is robust even if labels are non-monotonic.
    start_idx = df.columns.get_loc(start_col)
    end_idx = df.columns.get_loc(end_col)

    if not isinstance(start_idx, (int, np.integer)) or not isinstance(
        end_idx, (int, np.integer)
    ):
        raise ValueError("start_col or end_col is duplicated in the DataFrame.")

    if start_idx > end_idx:
        raise ValueError("start_col occurs after end_col in the spreadsheet.")

    X = df.iloc[:, start_idx : end_idx + 1].copy()
    X = X.loc[:, [c for c in X.columns if not re.match(r"^(TR|TL|AR|AL)_", c)]]

    # Keep only patients whose outcome belongs to classes A-D.
    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid].astype(int)

    # Logistic regression + median imputation require numeric predictors.
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(
            "Non-numeric predictors found in X. Encode or remove these columns first: "
            f"{non_numeric}"
        )

    print("\nX shape:", X.shape)
    print("y shape:", y.shape)
    print("\nBinary class frequency:")
    print(y.value_counts().sort_index())

    return X, y


def bootstrap_oof_ci(
    y_true,
    y_pred,
    y_prob,
    n_bootstrap=5000,
    confidence_level=0.95,
    random_state=42,
):
    """
    Patient-level percentile bootstrap confidence intervals from pooled
    out-of-fold predictions.

    Each bootstrap replicate samples patients with replacement from the pooled
    outer-CV predictions. Replicates containing only one true class are skipped
    because ROC-AUC is undefined for them.

    Returns
    -------
    ci_df : pandas.DataFrame
        Point estimate and bootstrap percentile CI for each metric.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if not (len(y_true) == len(y_pred) == len(y_prob)):
        raise ValueError("y_true, y_pred, and y_prob must have the same length.")
    if len(y_true) == 0:
        raise ValueError("No out-of-fold predictions were supplied.")
    if np.unique(y_true).size < 2:
        raise ValueError("Both outcome classes are required for ROC-AUC.")

    def calculate_metrics(yt, yp, ypr):
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
        specificity = tn / (tn + fp) if (tn + fp) else np.nan

        return {
            "Accuracy": accuracy_score(yt, yp),
            "AUC": roc_auc_score(yt, ypr),
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "Precision": precision_score(yt, yp, zero_division=0),
            "F1": f1_score(yt, yp, zero_division=0),
            "MCC": matthews_corrcoef(yt, yp),
        }

    point_estimates = calculate_metrics(y_true, y_pred, y_prob)
    bootstrap_values = {metric: [] for metric in point_estimates}

    rng = np.random.default_rng(random_state)
    n_patients = len(y_true)

    valid_replicates = 0
    attempted_replicates = 0

    while valid_replicates < n_bootstrap:
        attempted_replicates += 1
        indices = rng.integers(0, n_patients, size=n_patients)

        yt = y_true[indices]

        # AUC is undefined when a bootstrap sample contains only one class.
        if np.unique(yt).size < 2:
            continue

        yp = y_pred[indices]
        ypr = y_prob[indices]
        metrics = calculate_metrics(yt, yp, ypr)

        for metric, value in metrics.items():
            if np.isfinite(value):
                bootstrap_values[metric].append(value)

        valid_replicates += 1

    alpha = 1.0 - confidence_level
    lower_q = 100.0 * alpha / 2.0
    upper_q = 100.0 * (1.0 - alpha / 2.0)

    rows = []
    for metric, point in point_estimates.items():
        values = np.asarray(bootstrap_values[metric], dtype=float)

        rows.append(
            {
                "Metric": metric,
                "Estimate": point,
                "CI95_lower": np.percentile(values, lower_q),
                "CI95_upper": np.percentile(values, upper_q),
                "Bootstrap_samples": len(values),
            }
        )

    ci_df = pd.DataFrame(rows)

    print("\n" + "=" * 72)
    print("PATIENT-LEVEL BOOTSTRAP 95% CI FROM POOLED OOF PREDICTIONS")
    print("=" * 72)
    print(f"Patients             : {n_patients}")
    print(f"Valid bootstrap runs : {valid_replicates}")
    print(f"Attempts             : {attempted_replicates}")
    print(ci_df.round(3).to_string(index=False))

    return ci_df

def evaluate_nested_cv(
    X, y, n_splits=3, random_state=42, out_dir=None, bootstrap_samples=5000
):
    """Nested CV with fixed motor totals and L2 logistic regression."""
    counts = y.value_counts()
    if len(counts) != 2 or counts.min() < n_splits or any(int(n) - int(np.ceil(n / n_splits)) < n_splits for n in counts):
        raise ValueError(f"Insufficient class counts for {n_splits}-fold nested CV: {counts.to_dict()}. Reduce n_splits or review the dataset.")

    classifier_c_grid = [0.1, 0.3, 1.0, 3.0, 10.0]

    outer_cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    results = []
    selected_features_each_fold = []
    selected_coefficients_each_fold = []

    y_true_all = []
    y_pred_all = []
    y_prob_all = []
    patient_ids_all = []
    folds_all = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        print("\n" + "=" * 72)
        print(f"OUTER FOLD {fold}")
        print("=" * 72)

        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        if X_train.isna().all(axis=0).any():
            raise ValueError("A motor total is entirely missing in an outer training fold.")
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(penalty="l2", solver="liblinear",
                class_weight="balanced", max_iter=5000, random_state=random_state)),
        ])
        param_grid = {"classifier__C": classifier_c_grid}

        inner_cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state + fold,
        )

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )

        # IMPORTANT: all preprocessing are fit only on
        # this outer fold's training patients.
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        selected_features = X_train.columns.tolist()

        final_coefs = best_model.named_steps["classifier"].coef_[0]
        selected_coefficients = dict(zip(selected_features, final_coefs))

        selected_features_each_fold.append(selected_features)
        selected_coefficients_each_fold.append(selected_coefficients)

        # Preserve legacy output columns; no predictors are removed.
        n_after_domain = n_after_correlation = len(selected_features)
        n_removed_correlation = 0
        print("Fixed number of predictors:", len(selected_features))
        print("Best classifier C:", grid.best_params_["classifier__C"])
        print("\nSelected predictors and final-model coefficients:")
        for feature, coef in selected_coefficients.items():
            print(f"  {feature:45s} {coef: .4f}")

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        precision = precision_score(y_test, y_pred, zero_division=0)
        sensitivity = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)

        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()
        specificity = tn / (tn + fp) if (tn + fp) else np.nan

        results.append(
            {
                "Fold": fold,
                "N_features": len(selected_features),
                "N_after_domain_grouping": n_after_domain,
                "N_removed_correlation": n_removed_correlation,
                "N_after_correlation_filtering": n_after_correlation,
                "Accuracy": accuracy,
                "AUC": auc,
                "Sensitivity": sensitivity,
                "Specificity": specificity,
                "Precision": precision,
                "F1": f1,
                "MCC": mcc,
            }
        )

        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(y_pred.tolist())
        y_prob_all.extend(y_prob.tolist())
        patient_ids_all.extend(y_test.index.tolist())
        folds_all.extend([fold] * len(y_test))

        print("\nFold performance:")
        print(f"  Accuracy    : {accuracy:.3f}")
        print(f"  AUC         : {auc:.3f}")
        print(f"  Sensitivity : {sensitivity:.3f}")
        print(f"  Specificity : {specificity:.3f}")
        print(f"  Precision   : {precision:.3f}")
        print(f"  F1          : {f1:.3f}")
        print(f"  MCC         : {mcc:.3f}")

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 72)
    print("3-FOLD NESTED CROSS-VALIDATION RESULTS")
    print("=" * 72)
    print(results_df.to_string(index=False))

    metric_cols = [
        "Accuracy",
        "AUC",
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1",
        "MCC",
    ]

    print("\nMean performance:")
    print(results_df[metric_cols].mean().round(3))

    print("\nStandard deviation:")
    print(results_df[metric_cols].std().round(3))

    print("\nOverall out-of-fold performance:")
    print(f"  Accuracy : {accuracy_score(y_true_all, y_pred_all):.3f}")
    print(f"  AUC      : {roc_auc_score(y_true_all, y_prob_all):.3f}")
    print(f"  MCC      : {matthews_corrcoef(y_true_all, y_pred_all):.3f}")

    # Save pooled out-of-fold predictions and calculate patient-level
    # bootstrap confidence intervals.
    oof_df = pd.DataFrame({
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "y_prob": y_prob_all,
        "Patient_ID": patient_ids_all,
        "Fold": folds_all,
    })

    bootstrap_ci_df = bootstrap_oof_ci(
        y_true_all,
        y_pred_all,
        y_prob_all,
        n_bootstrap=bootstrap_samples,
        confidence_level=0.95,
        random_state=random_state,
    )

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(out_dir / "oof_predictions.csv", index=False)
        bootstrap_ci_df.to_csv(out_dir / "bootstrap_95CI.csv", index=False)

    # Fixed predictor usage across outer folds (legacy output format).
    all_selected = [
        feature
        for fold_features in selected_features_each_fold
        for feature in fold_features
    ]

    selection_frequency = (
        pd.Series(all_selected, dtype="object")
        .value_counts()
        .rename_axis("Feature")
        .reset_index(name="Selected_folds")
    )
    selection_frequency["Selection_percentage"] = (
        selection_frequency["Selected_folds"] / n_splits * 100
    ).round(1)

    print("\n" + "=" * 72)
    print("FEATURE-SELECTION STABILITY")
    print("=" * 72)
    print(selection_frequency.to_string(index=False))

    stable_features = selection_frequency.loc[
        selection_frequency["Selected_folds"] >= 2, "Feature"
    ].tolist()

    print("\nStable predictors (selected in at least 2 of 3 outer folds):")
    if stable_features:
        for feature in stable_features:
            print(" ", feature)
    else:
        print("  None. Feature selection is unstable across folds.")

    return (
        results_df,
        selection_frequency,
        selected_features_each_fold,
        bootstrap_ci_df,
        oof_df,
    )


METRIC_COLUMNS = [
    "Accuracy", "AUC", "Sensitivity", "Specificity", "Precision", "F1", "MCC"
]


CALIBRATION_METRIC_COLUMNS = ["Brier_score", "Calibration_intercept", "Calibration_slope"]


def calculate_calibration_metrics(y_true, y_prob):
    """Compute Brier score, calibration-in-the-large intercept, and slope.

    The intercept is fitted with the original log-odds as an OFFSET (slope=1).
    The slope is fitted jointly with a free intercept. The two intercepts are
    therefore not the same parameter. Return NaN for non-estimable coefficients
    (e.g. complete separation), rather than reporting misleading extremes.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError("y_true and y_prob must be nonempty 1-D arrays of equal length")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Calibration requires binary outcomes and finite probabilities in [0, 1]")
    result = {"Brier_score": float(brier_score_loss(y, p)),
              "Calibration_intercept": np.nan, "Calibration_slope": np.nan}
    if np.unique(y).size < 2:
        return result
    # Clipping is necessary only for logit regression, not for the Brier score.
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerfectSeparationWarning)
        try:
            fit = sm.GLM(y, np.ones((len(y), 1)),
                         family=sm.families.Binomial(), offset=lp).fit()
            if fit.converged and np.isfinite(fit.params[0]):
                result["Calibration_intercept"] = float(fit.params[0])
        except (ValueError, np.linalg.LinAlgError, OverflowError):
            pass
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerfectSeparationWarning)
        try:
            fit = sm.GLM(y, sm.add_constant(lp, has_constant="add"),
                         family=sm.families.Binomial()).fit()
            separated = any(issubclass(w.category, PerfectSeparationWarning) for w in caught)
            if fit.converged and not separated and np.ptp(lp) > 0 and max(lp[y==0]) > min(lp[y==1]) and max(lp[y==1]) > min(lp[y==0]) and np.all(np.isfinite(fit.params)):
                result["Calibration_slope"] = float(fit.params[1])
        except (ValueError, np.linalg.LinAlgError, OverflowError):
            pass
    return result


def plot_repeated_calibration(all_oof_df, out_dir, n_bins=10,
                              n_bootstrap=10000, random_state=42):
    """Reliability diagram using held-out predictions from repeated nested CV.

    Bin edges are fixed across repetitions, including empty-bin handling.
    Bootstrap units are patients, retaining all repeated predictions.
    Pointwise intervals condition on fixed OOF predictions.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    required = {"Repeat", "y_true", "y_prob"}
    if not required.issubset(all_oof_df.columns):
        raise ValueError(f"OOF data missing columns: {sorted(required - set(all_oof_df))}")
    data = all_oof_df.copy()
    if not np.all(np.isfinite(data["y_prob"])) or not data["y_prob"].between(0, 1).all():
        raise ValueError("Predicted probabilities must be finite and between 0 and 1")
    if not data["y_true"].isin([0, 1]).all():
        raise ValueError("Calibration requires binary 0/1 outcomes")

    edges = np.linspace(0, 1, n_bins + 1)
    data["Bin"] = np.minimum(np.searchsorted(edges, data["y_prob"], side="right") - 1,
                             n_bins - 1)
    # For values exactly 0 the searchsorted result is bin 0.
    run_rows = []
    for rep, group in data.groupby("Repeat", sort=True):
        seed = group["Random_state"].iloc[0] if "Random_state" in group else np.nan
        for bin_idx in range(n_bins):
            g = group[group["Bin"] == bin_idx]
            run_rows.append({
                "Repeat": rep, "Random_state": seed, "Bin": bin_idx + 1,
                "Bin_lower": edges[bin_idx], "Bin_upper": edges[bin_idx + 1],
                "N": len(g),
                "Mean_predicted_probability": g["y_prob"].mean() if len(g) else np.nan,
                "Observed_positive_fraction": g["y_true"].mean() if len(g) else np.nan,
            })
    bins_df = pd.DataFrame(run_rows)
    bins_df.to_csv(out_dir / "calibration_bins_by_repeat.csv", index=False)

    reps = sorted(data["Repeat"].unique())
    boot = curve_bootstrap(data, n_bins, n_bootstrap, random_state)
    rows = []
    for j in range(n_bins):
        g = bins_df[(bins_df["Bin"] == j+1) & (bins_df["N"] > 0)]
        lo, hi, valid, patients = boot[j]
        rows.append(dict(Bin=j+1, Bin_lower=edges[j], Bin_upper=edges[j+1],
            N_repeats_nonempty=len(g), Total_predictions=int(g["N"].sum()),
            Mean_predicted_probability=g["Mean_predicted_probability"].mean(),
            Mean_observed_positive_fraction=g["Observed_positive_fraction"].mean(),
            CI95_lower=lo, CI95_upper=hi, Bootstrap_samples=valid,
            Bootstrap_requested=n_bootstrap, Unique_patients_in_bin=patients))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "calibration_curve_mean_95CI.csv", index=False)

    # One overall reliability curve from ALL held-out predictions combined.
    # Every patient appears once per repetition, so these rows are dependent;
    # this is a descriptive pooled curve rather than an external-validation CI.
    pooled_rows = []
    for j in range(n_bins):
        g = data.loc[data["Bin"] == j]
        pooled_rows.append({
            "Bin": j + 1,
            "Bin_lower": edges[j],
            "Bin_upper": edges[j + 1],
            "N_predictions": len(g),
            "Mean_predicted_probability": g["y_prob"].mean() if len(g) else np.nan,
            "Observed_positive_fraction": g["y_true"].mean() if len(g) else np.nan,
        })
    pooled_df = pd.DataFrame(pooled_rows)
    pooled_df.to_csv(out_dir / "calibration_pooled_all_repeats.csv", index=False)

    fig_all, ax_all = plt.subplots(figsize=(7.1, 6.3))
    ax_all.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
    nonempty = pooled_df["N_predictions"] > 0
    ax_all.plot(
        pooled_df.loc[nonempty, "Mean_predicted_probability"],
        pooled_df.loc[nonempty, "Observed_positive_fraction"],
        marker="o", color="tab:blue", linewidth=2.3, markersize=6,
        label=f"Pooled OOF calibration ({len(reps)} repetitions)",
    )
    ax_all.set(xlim=(0, 1), ylim=(0, 1),
               xlabel="Mean predicted probability", ylabel="Observed positive fraction",
               title="Overall calibration: all nested-CV repetitions pooled")
    ax_all.grid(alpha=0.2)
    ax_all.legend(loc="best", fontsize=9)
    fig_all.tight_layout()
    fig_all.savefig(out_dir / "calibration_pooled_all_repeats.png", dpi=300)
    fig_all.savefig(out_dir / "calibration_pooled_all_repeats.pdf")
    plt.close(fig_all)
    print(f"Overall pooled calibration figure: {out_dir / 'calibration_pooled_all_repeats.png'}")

    calibration_rows = []
    for rep, group in data.groupby("Repeat", sort=True):
        row = {"Repeat": rep}
        if "Random_state" in group:
            row["Random_state"] = group["Random_state"].iloc[0]
        row.update(calculate_calibration_metrics(group["y_true"], group["y_prob"]))
        calibration_rows.append(row)
    calibration_df = pd.DataFrame(calibration_rows)
    calibration_df.to_csv(out_dir / "calibration_metrics_by_repeat.csv", index=False)
    calibration_df[["Repeat", "Brier_score"]].to_csv(
        out_dir / "calibration_brier_by_repeat.csv", index=False)
    calibration_summary = summarize(data, calibration_df, n_bootstrap, random_state + 1, calibration=True)
    calibration_summary.to_csv(out_dir / "calibration_metrics_mean_95CI.csv", index=False)
    print("\nCalibration metrics across nested-CV repetitions:")
    print(calibration_summary.round(4).to_string(index=False))
    if calibration_df[["Calibration_intercept", "Calibration_slope"]].isna().any().any():
        print("WARNING: Some calibration coefficients were non-estimable; "
              "their summaries exclude NaN repetitions.")

    fig, ax = plt.subplots(figsize=(7.1, 6.3))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=1.4,
            label="Perfect calibration")
    for rep in reps:
        r = bins_df[bins_df["Repeat"] == rep]
        good = r["N"].to_numpy() > 0
        if good.any():
            ax.plot(r.loc[good, "Mean_predicted_probability"],
                    r.loc[good, "Observed_positive_fraction"],
                    color="steelblue", alpha=0.18, lw=0.8)
    good = summary["N_repeats_nonempty"].to_numpy() > 0
    x = summary.loc[good, "Mean_predicted_probability"].to_numpy()
    y = summary.loc[good, "Mean_observed_positive_fraction"].to_numpy()
    lower = summary.loc[good, "CI95_lower"].to_numpy()
    upper = summary.loc[good, "CI95_upper"].to_numpy()
    if len(reps) >= 1:
        ax.fill_between(x, lower, upper, color="darkorange", alpha=0.22,
                        label="Pointwise patient-bootstrap 95% CI")
    ax.plot(x, y, marker="o", markersize=5.5, color="darkorange", lw=2.3,
            label=f"Mean calibration ({len(reps)} repetitions)")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
           ylabel="Observed positive fraction", title="Repeated nested-CV calibration")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_repeated_nested_cv.png", dpi=300)
    fig.savefig(out_dir / "calibration_repeated_nested_cv.pdf")
    plt.close(fig)
    print(f"Calibration figure: {out_dir / 'calibration_repeated_nested_cv.png'}")
    print(f"Mean Brier score across repetitions: {calibration_df['Brier_score'].mean():.4f}")
    return bins_df, summary, calibration_df


def main():
    parser = argparse.ArgumentParser(
        description="Repeated nested CV for SCI L2/logistic regression."
    )
    parser.add_argument("--preselect", required=True,
                        choices=["both", "left", "right", "mean", "smaller", "larger"])
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--input", default="data_SCI_6m_eng.xlsx")
    parser.add_argument("--n_splits", type=int, default=3)
    parser.add_argument("--random_state", type=int, default=42,
                        help="Starting seed; repeat i uses random_state + i.")
    parser.add_argument("--calibration_bins", type=int, default=10,
                        help="Number of equal-width calibration bins (default: 10).")
    parser.add_argument("--n_time", type=int, required=True,
                        help="Number of independent nested CV repetitions.")
    parser.add_argument("--bootstrap_samples", type=int, default=5000,
                        help="Patient bootstrap resamples per run and for aggregate cluster CI.")
    args = parser.parse_args()
    if args.n_time < 1:
        parser.error("--n_time must be >= 1")
    if args.n_splits < 2:
        parser.error("--n_splits must be >= 2")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap_samples must be >= 1")
    if args.calibration_bins < 2:
        parser.error("--calibration_bins must be >= 2")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("SCI L2 LOGISTIC REGRESSION — REPEATED NESTED CROSS-VALIDATION")
    print("=" * 72)
    print(f"Input: {args.input} | preselect: {args.preselect} | repeats: {args.n_time}")
    print(f"Seeds: {args.random_state} through {args.random_state + args.n_time - 1}")

    df = read_dataset(args.input)
    X, y = prep_dataset(df)
    X = preselect_motor_totals(X, method=args.preselect)
    expected_count = 2 if args.preselect == "both" else 1
    if X.shape[1] != expected_count:
        raise ValueError(f"Expected {expected_count} motor totals, got {X.shape[1]}")

    print("\nX shape after preselection:", X.shape)
    pd.DataFrame({"Predictor": X.columns}).to_csv(
        out_dir / "preselected_predictors.csv", index=False)

    report_run(args, df, X, y, __file__)

    all_fold_results = []
    all_repeat_metrics = []
    all_fold_predictors = []
    all_oof = []
    all_run_bootstraps = []
    all_feature_frequencies = []

    for i in range(args.n_time):
        repeat = i + 1
        seed = args.random_state + i
        run_dir = out_dir / f"repeat_{repeat:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'#' * 72}\nREPEAT {repeat}/{args.n_time}  random_state={seed}\n{'#' * 72}", flush=True)

        (results_df, selection_frequency, selected_features_each_fold,
         bootstrap_ci_df, oof_df) = evaluate_nested_cv(
            X, y, n_splits=args.n_splits, random_state=seed,
            out_dir=run_dir, bootstrap_samples=args.bootstrap_samples)

        # Keep full output for each run, as in the original script.
        results_df.to_csv(run_dir / "nested_cv_results.csv", index=False)
        selection_frequency.to_csv(run_dir / "feature_selection_frequency.csv", index=False)
        fold_rows = [
            {"Fold": fold, "Rank": rank, "Predictor": feature}
            for fold, features in enumerate(selected_features_each_fold, start=1)
            for rank, feature in enumerate(features, start=1)
        ]
        pd.DataFrame(fold_rows, columns=["Fold", "Rank", "Predictor"]).to_csv(
            run_dir / "selected_predictors_by_fold.csv", index=False)

        folds = results_df.copy()
        folds.insert(0, "Random_state", seed)
        folds.insert(0, "Repeat", repeat)
        all_fold_results.append(folds)

        # Use pooled OOF metrics for each repetition, not the mean of fold metrics.
        # Each patient has exactly one held-out prediction per repetition.
        run_scores = bootstrap_ci_df.set_index("Metric")["Estimate"]
        all_repeat_metrics.append({"Repeat": repeat, "Random_state": seed,
                                   **{m: float(run_scores[m]) for m in METRIC_COLUMNS}})
        all_run_bootstraps.append(bootstrap_ci_df.assign(Repeat=repeat, Random_state=seed))
        all_oof.append(oof_df.assign(Repeat=repeat, Random_state=seed))
        all_fold_predictors.extend({"Repeat": repeat, "Random_state": seed, **row}
                                   for row in fold_rows)
        all_feature_frequencies.append(selection_frequency.assign(
            Repeat=repeat, Random_state=seed))

        # Checkpoint aggregate results after every completed run.
        pd.concat(all_fold_results, ignore_index=True).to_csv(
            out_dir / "all_fold_results.csv", index=False)
        pd.DataFrame(all_repeat_metrics).to_csv(
            out_dir / "repeat_metrics.csv", index=False)

    # Summarize the retained predictor counts across all outer folds.
    predictor_counts = pd.concat(all_fold_results, ignore_index=True)[[
        "Repeat", "Random_state", "Fold", "N_after_domain_grouping",
        "N_removed_correlation", "N_after_correlation_filtering", "N_features"
    ]]
    predictor_counts.to_csv(out_dir / "predictor_counts_by_fold.csv", index=False)
    counts = predictor_counts["N_after_correlation_filtering"]
    print("\nFIXED MOTOR PREDICTOR COUNTS")
    print(f"Number of outer folds: {len(counts)}")
    print(f"Mean: {counts.mean():.2f}")
    print(f"Standard deviation: {counts.std():.2f}")
    print(f"Minimum: {counts.min()}")
    print(f"Maximum: {counts.max()}")

    repeats_df = pd.DataFrame(all_repeat_metrics)
    summary = summarize(pd.concat(all_oof, ignore_index=True), repeats_df,
        args.bootstrap_samples, args.random_state + args.n_time)
    summary.to_csv(out_dir / "metrics_mean_95CI.csv", index=False)

    combined_oof = pd.concat(all_oof, ignore_index=True)
    combined_oof.to_csv(out_dir / "all_oof_predictions.csv", index=False)
    plot_repeated_calibration(combined_oof, out_dir,
                              n_bins=args.calibration_bins,
                              n_bootstrap=args.bootstrap_samples,
                              random_state=args.random_state + args.n_time + 1)
    pd.concat(all_run_bootstraps, ignore_index=True).to_csv(
        out_dir / "all_run_bootstrap_95CI.csv", index=False)
    pd.concat(all_feature_frequencies, ignore_index=True).to_csv(
        out_dir / "all_feature_selection_frequency.csv", index=False)
    pd.DataFrame(all_fold_predictors,
                 columns=["Repeat", "Random_state", "Fold", "Rank", "Predictor"]
                 ).to_csv(out_dir / "all_selected_predictors_by_fold.csv", index=False)

    selected = pd.DataFrame(all_fold_predictors)
    feature_summary = (selected.groupby("Predictor", as_index=False)
                       .size().rename(columns={"size": "Selected_folds"})
                       .sort_values(["Selected_folds", "Predictor"],
                                    ascending=[False, True]))
    feature_summary["Selection_percentage"] = (
        feature_summary["Selected_folds"] / (args.n_splits * args.n_time) * 100
    )
    feature_summary.to_csv(out_dir / "feature_selection_frequency_overall.csv", index=False)

    settings = {"input": args.input, "preselect": args.preselect,
                "out_dir": str(out_dir), "n_splits": args.n_splits,
                "initial_random_state": args.random_state, "n_time": args.n_time,
                "n_patients": len(y), "n_predictors_after_preselection": X.shape[1],
                "bootstrap_samples": args.bootstrap_samples,
                "calibration_bins": args.calibration_bins,
                "aggregate_CI_method": "Patient-cluster percentile bootstrap of fixed OOF metric means"}
    pd.DataFrame(settings.items(), columns=["Setting", "Value"]).to_csv(
        out_dir / "run_settings.csv", index=False)

    print("\n" + "=" * 72)
    print("MEAN PERFORMANCE ACROSS NESTED-CV REPETITIONS (95% BOOTSTRAP CI)")
    print("=" * 72)
    print(summary.round(4).to_string(index=False))
    if args.n_time == 1:
        print("NOTE: n_time=1; between-repeat SD is undefined; patient bootstrap CI is available.")
    print(f"\nResults saved in: {out_dir}")
    print("Summary: metrics_mean_95CI.csv; run metrics: repeat_metrics.csv")


if __name__ == "__main__":
    main()
