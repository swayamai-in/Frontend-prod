
import argparse
import os
import os.path as op
import pandas as pd
import numpy as np
import joblib


def _load(file_path: str) -> pd.DataFrame:
    _, ext = op.splitext(file_path.lower())
    if ext == '.csv':
        return pd.read_csv(file_path)
    else:
        return pd.read_excel(file_path)


def main():
    p = argparse.ArgumentParser(description='Run anomaly detection (numeric) using saved artifacts')
    p.add_argument('--input', required=True, help='Path to input CSV/Excel with numeric columns')
    p.add_argument('--output', required=True, help='Path to write CSV with is_anomaly and anomaly_score')
    args = p.parse_args()

    df = _load(args.input)
    num_df = df.select_dtypes(include=[np.number]).copy()
    if num_df.shape[1] == 0:
        raise SystemExit('No numeric columns found in input file.')

    here = op.dirname(op.abspath(__file__))
    imputer = joblib.load(op.join(here, 'imputer.pkl'))
    scaler = joblib.load(op.join(here, 'scaler.pkl'))
    model = joblib.load(op.join(here, 'anomaly_model.pkl'))

    X = scaler.transform(imputer.transform(num_df.values))
    labels = model.predict(X)
    # decision_function/decision_scores_ might differ; try both
    scores = getattr(model, 'decision_scores_', None)
    if scores is None:
        try:
            scores = model.decision_function(X)
        except Exception:
            scores = None
    if scores is None:
        # fallback: zeros
        scores = np.zeros(len(labels))

    out = num_df.copy()
    out['is_anomaly'] = labels
    out['anomaly_score'] = scores
    out.to_csv(args.output, index=False)

    print('Wrote', args.output)

if __name__ == '__main__':
    main()
