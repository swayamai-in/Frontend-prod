
import argparse
import os.path as op
import os
import pandas as pd
import joblib


def _load(file_path: str) -> pd.DataFrame:
    _, ext = op.splitext(file_path.lower())
    if ext == '.csv':
        return pd.read_csv(file_path)
    else:
        return pd.read_excel(file_path)


def main():
    p = argparse.ArgumentParser(description='Apply classification model (numerical/categorical) to new data')
    p.add_argument('--input', required=True, help='Path to input CSV/Excel with the same feature columns used for training')
    p.add_argument('--output', required=True, help='Path to write predictions CSV')
    args = p.parse_args()

    here = op.dirname(op.abspath(__file__))
    model = joblib.load(op.join(here, 'classification_model.pkl'))

    # Optional label encoder for models trained on encoded labels (e.g., XGBoost)
    le = None
    le_path = op.join(here, 'label_encoder.pkl')
    if op.exists(le_path):
        try:
            le = joblib.load(le_path)
        except Exception:
            le = None

    df = _load(args.input)
    preds = model.predict(df)
    if le is not None:
        try:
            preds = le.inverse_transform(preds)
        except Exception:
            pass

    out = pd.DataFrame({'predicted_label': preds})
    # probabilities (if available)
    try:
        proba = model.predict_proba(df)
        classes = None
        if le is not None:
            classes = getattr(le, 'classes_', None)
        if classes is None:
            classes = getattr(model.named_steps['clf'], 'classes_', None)
        if classes is not None:
            import numpy as np
            proba_df = pd.DataFrame(proba, columns=[f'proba_{c}' for c in classes])
            proba_df['proba_max'] = proba_df.max(axis=1)
            out = pd.concat([out, proba_df], axis=1)
    except Exception:
        pass

    out.to_csv(args.output, index=False)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
