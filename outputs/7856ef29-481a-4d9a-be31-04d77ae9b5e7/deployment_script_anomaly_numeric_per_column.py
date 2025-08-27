
import argparse
import os
import os.path as op
import re
import pandas as pd
import numpy as np
import joblib


def _safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "col"


def _load(file_path: str) -> pd.DataFrame:
    _, ext = op.splitext(file_path.lower())
    if ext == '.csv':
        return pd.read_csv(file_path)
    else:
        return pd.read_excel(file_path)


def main():
    p = argparse.ArgumentParser(description='Apply saved per-column anomaly model to new data')
    p.add_argument('--input', required=True, help='Path to input CSV/Excel with the column present')
    p.add_argument('--output', required=True, help='Path to write CSV with <col>_is_anomaly and <col>_score')
    p.add_argument('--column', required=True, help='Column name in the input to score')
    p.add_argument('--id-column', default=None, help='Optional identifier column to include in the output')
    p.add_argument('--artifacts-dir', default=None, help='Directory containing imputer_*.pkl, scaler_*.pkl, anomaly_model_*.pkl; defaults to this script\'s directory')
    p.add_argument('--artifact-name', default=None, help='Override safe artifact name if different from the column name')
    args = p.parse_args()

    df = _load(args.input)
    if args.column not in df.columns:
        raise SystemExit(f"Column '{args.column}' not found in input.")

    safe = args.artifact_name or _safe_name(args.column)
    here = args.artifacts_dir or op.dirname(op.abspath(__file__))
    imp_path = op.join(here, f'imputer_{safe}.pkl')
    sc_path = op.join(here, f'scaler_{safe}.pkl')
    mdl_path = op.join(here, f'anomaly_model_{safe}.pkl')
    if not (op.exists(imp_path) and op.exists(sc_path) and op.exists(mdl_path)):
        raise SystemExit('Required artifacts not found for column: ' + args.column)

    imputer = joblib.load(imp_path)
    scaler = joblib.load(sc_path)
    model = joblib.load(mdl_path)

    # build 2D matrix for the single column
    col_df = pd.DataFrame({args.column: pd.to_numeric(df[args.column], errors='coerce')})
    X = scaler.transform(imputer.transform(col_df.values))
    labels = model.predict(X)
    scores = getattr(model, 'decision_scores_', None)
    if scores is None:
        try:
            scores = model.decision_function(X)
        except Exception:
            scores = None
    if scores is None:
        scores = np.zeros(len(labels))

    out_cols = {}
    if args.id_column and args.id_column in df.columns:
        out_cols[args.id_column] = df[args.id_column].values
    out_cols[f"{args.column}_is_anomaly"] = labels
    out_cols[f"{args.column}_score"] = scores
    out = pd.DataFrame(out_cols)
    out.to_csv(args.output, index=False)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
