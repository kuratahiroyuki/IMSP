"""Aggregate reporting and reproducibility metadata (no patient-level exports)."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import pandas as pd


def report_run(args, df, X, y, script):
    """Record cohort flow and missingness before fold-specific imputation."""
    out = Path(args.out_dir)
    source = Path(args.input)
    raw = pd.read_excel(source)
    flow = dict(input_rows=len(raw), after_baseline_filter=len(df),
                analyzed_rows=len(y), excluded_baseline=len(raw)-len(df),
                excluded_after_baseline=len(df)-len(y),
                outcome_0=int((y == 0).sum()), outcome_1=int((y == 1).sum()))
    pd.DataFrame([flow]).to_csv(out / 'cohort_flow.csv', index=False)
    pd.DataFrame({'Predictor': X.columns, 'Missing_n': X.isna().sum().values,
                  'Missing_fraction': X.isna().mean().values}).to_csv(
                      out / 'predictor_missingness.csv', index=False)
    metadata = {'script': Path(script).name, 'arguments': vars(args),
                'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'python': platform.python_version(), 'platform': platform.platform(),
                'packages': {p: version(p) for p in ['numpy','pandas','scipy',
                    'scikit-learn','statsmodels','matplotlib','openpyxl']},
                'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(script).resolve().parent.glob('*.py'))},
                'positive_outcome': 'Six-month AIS D', 'negative_outcome': 'Six-month AIS A/B/C',
                'validation': 'Repeated stratified nested cross-validation; one row assumed per patient',
                'uncertainty': 'Patient bootstrap of fixed out-of-fold predictions; no model refitting'}
    (out / 'reproducibility.json').write_text(json.dumps(metadata, indent=2)+'\n')
