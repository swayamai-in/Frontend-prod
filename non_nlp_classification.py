import os
import os.path as op
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
import joblib


def _load_dataframe(file_path: str) -> pd.DataFrame:
    _, ext = op.splitext(file_path.lower())
    if ext == '.csv':
        return pd.read_csv(file_path)
    elif ext in ('.xlsx', '.xls'):
        return pd.read_excel(file_path)
    else:
        raise ValueError('Unsupported file format. Please upload CSV or Excel.')


def _build_preprocessor(df: pd.DataFrame, feat_cols: List[str]) -> Tuple[ColumnTransformer, List[str], List[str]]:
    cols = [c for c in feat_cols if c in df.columns]
    if not cols:
        raise ValueError('No valid feature columns selected.')
    X_df = df[cols]
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in cols if c not in num_cols]

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
    ])
    # Build OneHotEncoder compatible across scikit-learn versions
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)  # sklearn >=1.2
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)  # sklearn <1.2

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('oh', ohe)
    ])

    pre = ColumnTransformer(
        transformers=[
            ('num', num_pipe, num_cols),
            ('cat', cat_pipe, cat_cols),
        ],
        remainder='drop'
    )
    return pre, num_cols, cat_cols


def _candidates(random_state: int = 42) -> Dict[str, Any]:
    return {
        'logistic_regression': LogisticRegression(max_iter=200, n_jobs=None, solver='lbfgs'),
        'random_forest': RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1),
        'gradient_boosting': GradientBoostingClassifier(random_state=random_state),
        'extra_trees': ExtraTreesClassifier(n_estimators=400, random_state=random_state, n_jobs=-1),
        'svc_rbf': SVC(kernel='rbf', probability=True, random_state=random_state),
    }


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None) -> Dict[str, float]:
    avg = 'macro'
    out = {
        'f1_macro': float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
    }
    # ROC-AUC (only for binary or multilabel-binarized probabilities)
    try:
        if y_proba is not None:
            if y_proba.ndim == 1 or (y_proba.ndim == 2 and y_proba.shape[1] == 2):
                # binary: use positive class prob
                pos = y_proba if y_proba.ndim == 1 else y_proba[:, 1]
                out['roc_auc'] = float(roc_auc_score(y_true, pos))
    except Exception:
        pass
    return out


def non_nlp_classification_process(file_path: str, fields: List[str], label: str, output_folder: str):
    """
    Train multiple classifiers for mixed numerical/categorical features and select the best
    by F1-macro on a stratified hold-out set (tie-breaker: balanced accuracy). Writes:
    - classification_results.xlsx (per-model metrics + report + confusion matrix)
    - classification_model.pkl (best pipeline with preprocessing)
    - sample_prediction_classification.csv (first 10 predictions with probabilities)
    - deployment_script_non_nlp_classification.py (CLI to apply the model to new data)
    Returns: (summary_df, outputs_list, num_models)
    """
    os.makedirs(output_folder, exist_ok=True)
    df = _load_dataframe(file_path)

    if not label or label not in df.columns:
        raise ValueError('Target/label column is missing or not found in the dataset.')

    # Drop rows with missing label
    df = df.dropna(subset=[label]).copy()
    y = np.asarray(df[label].astype(str).values)  # ensure labels are numpy array of strings

    pre, num_cols, cat_cols = _build_preprocessor(df, fields or [c for c in df.columns if c != label])

    X = df[num_cols + cat_cols]

    # Train/test split with stratify
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = _candidates()
    results: Dict[str, Dict[str, Any]] = {}

    for name, clf in models.items():
        pipe = Pipeline([
            ('pre', pre),
            ('clf', clf)
        ])
        pipe.fit(X_train, y_train)
        y_pred = np.asarray(pipe.predict(X_test))
        y_proba = None
        try:
            y_proba = pipe.predict_proba(X_test)
        except Exception:
            # some models (e.g., SVC without probability) won't have it; but we set probability=True above
            y_proba = None

        metrics = _evaluate(y_test, y_pred, y_proba)
        results[name] = {
            'pipeline': pipe,
            'metrics': metrics,
            'report': classification_report(y_test, y_pred, output_dict=False, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

    # pick best by (f1_macro, balanced_accuracy)
    best_name = None
    best_tuple = None
    for name, r in results.items():
        m = r['metrics']
        t = (m.get('f1_macro', -1.0), m.get('balanced_accuracy', -1.0))
        if best_tuple is None or t > best_tuple:
            best_tuple = t
            best_name = name

    assert best_name is not None
    best = results[best_name]

    # Save best model pipeline
    model_path = op.join(output_folder, 'classification_model.pkl')
    joblib.dump(best['pipeline'], model_path)

    # Build per-model metrics DataFrame
    metrics_rows = []
    for name, r in results.items():
        row = {'model': name}
        row.update(r['metrics'])
        metrics_rows.append(row)
    metrics_df = pd.DataFrame(metrics_rows).sort_values(['f1_macro', 'balanced_accuracy'], ascending=[False, False])

    # Write Excel report
    xlsx_path = op.join(output_folder, 'classification_results.xlsx')
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as w:
        metrics_df.to_excel(w, index=False, sheet_name='metrics')
        # confusion matrix for best model
        cm = pd.DataFrame(best['confusion_matrix'])
        cm.to_excel(w, index=False, sheet_name='confusion_matrix')
        # textual classification report for best model
        rep_df = pd.DataFrame({'report': best['report'].splitlines()})
        rep_df.to_excel(w, index=False, sheet_name='report')

    # Sample prediction file (first 10 rows of original X)
    sample_in = X.head(10).copy()
    sample_pred = best['pipeline'].predict(sample_in)
    proba_df = pd.DataFrame()
    try:
        proba = best['pipeline'].predict_proba(sample_in)
        if proba is not None:
            # construct proba columns per class label as known by the classifier
            classes = getattr(best['pipeline'].named_steps['clf'], 'classes_', None)
            if classes is not None and proba.ndim == 2:
                proba_df = pd.DataFrame(proba, columns=[f'proba_{c}' for c in classes])
                proba_df['proba_max'] = proba_df.max(axis=1)
    except Exception:
        pass

    sample_out = pd.concat([sample_in.reset_index(drop=True), pd.Series(sample_pred, name='predicted_label'), proba_df], axis=1)
    sample_csv = op.join(output_folder, 'sample_prediction_classification.csv')
    sample_out.to_csv(sample_csv, index=False)

    # Write deployment script
    dep_path = op.join(output_folder, 'deployment_script_non_nlp_classification.py')
    try:
        with open(dep_path, 'w', encoding='utf-8') as f:
            f.write(DEPLOYMENT_SCRIPT)
    except Exception:
        pass

    outputs = [op.basename(xlsx_path), op.basename(model_path), op.basename(sample_csv), op.basename(dep_path)]
    # Return per-model metrics as summary
    return metrics_df, outputs, len(models)


DEPLOYMENT_SCRIPT = r"""
import argparse
import os.path as op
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

    df = _load(args.input)
    preds = model.predict(df)
    out = pd.DataFrame({'predicted_label': preds})
    # probabilities (if available)
    try:
        proba = model.predict_proba(df)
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
"""
