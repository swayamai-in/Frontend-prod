import os
import os.path as op
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import joblib

# PyOD models
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.copod import COPOD
from pyod.models.ocsvm import OCSVM
from pyod.models.rod import ROD


def _load_dataframe(file_path: str) -> pd.DataFrame:
    _, ext = op.splitext(file_path.lower())
    if ext == '.csv':
        return pd.read_csv(file_path)
    elif ext in ('.xlsx', '.xls'):
        return pd.read_excel(file_path)
    else:
        raise ValueError('Unsupported file format. Please upload CSV or Excel.')


def _prepare_numeric_matrix(df: pd.DataFrame, fields: List[str] | None) -> Tuple[pd.DataFrame, np.ndarray, SimpleImputer, RobustScaler, List[str]]:
    # limit to selected fields if provided
    if fields:
        fields = [c for c in fields if c in df.columns]
        df = df[fields]
    # keep only numeric
    num_df = df.select_dtypes(include=[np.number]).copy()
    if num_df.shape[1] == 0:
        raise ValueError('No numeric features available for anomaly detection. Please select numeric columns.')
    cols = list(num_df.columns)
    # impute + scale
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(num_df.values)
    scaler = RobustScaler()
    X = scaler.fit_transform(X_imp)
    return num_df, X, imputer, scaler, cols


def _fit_models(X: np.ndarray, contamination: float = 0.1) -> Dict[str, Any]:
    models = {
        'isolation_forest': IForest(contamination=contamination, random_state=42),
        'knn': KNN(contamination=contamination),
        'lof': LOF(contamination=contamination),
        'copod': COPOD(),  # parameter-free
        'rod': ROD(),      # parameter-free
        'oneclass_svm': OCSVM(contamination=contamination),
    }
    results = {}
    for name, clf in models.items():
        clf.fit(X)
        # Ensure labels and scores are computed
        labels = clf.labels_ if hasattr(clf, 'labels_') else clf.predict(X)
        scores = clf.decision_scores_ if hasattr(clf, 'decision_scores_') else clf.decision_function(X)
        # Compute metrics (binary cluster silhouette/CH)
        if len(np.unique(labels)) >= 2:
            try:
                sil = silhouette_score(X, labels, metric='euclidean')
            except Exception:
                sil = -1.0
            try:
                ch = calinski_harabasz_score(X, labels)
            except Exception:
                ch = -1.0
        else:
            sil, ch = -1.0, -1.0
        results[name] = {
            'estimator': clf,
            'labels': labels.astype(int),
            'scores': np.asarray(scores).astype(float),
            'silhouette': float(sil),
            'calinski_harabasz': float(ch),
        }
    return results


def _pick_best(results: Dict[str, Dict[str, Any]]) -> str:
    # primary: silhouette (higher is better), tiebreaker: calinski-harabasz
    best_name = None
    best_tuple = None
    for name, r in results.items():
        t = (r['silhouette'], r['calinski_harabasz'])
        if best_tuple is None or t > best_tuple:
            best_tuple = t
            best_name = name
    return best_name or list(results.keys())[0]


def anomaly_detection_numeric_process(
    file_path: str,
    fields: List[str],
    output_folder: str,
    mode: str = 'all',
    index_column: str | None = None,
):
    """
    Run anomaly detection on numeric data using multiple detectors and select the best
    by silhouette score (then Calinski–Harabasz as tie-breaker).

    Params
    - file_path: path to uploaded CSV/Excel
    - fields: selected fields (can be empty to use all columns)
    - output_folder: where to write artifacts
    - mode: 'all' to use all numeric features; 'per_column' to run each numeric feature individually
    - index_column: optional column name from the input to include as an identifier in outputs

    Returns tuple: (summary_df, [list of output filenames], num_models)
    """
    os.makedirs(output_folder, exist_ok=True)

    df = _load_dataframe(file_path)

    outputs: List[str] = []

    if mode == 'per_column':
        # Run each numeric column independently (univariate)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if fields:
            num_cols = [c for c in num_cols if c in fields]
        if not num_cols:
            raise ValueError('No numeric columns available for per-column anomaly detection.')

        summary_rows = []
        # base frame with chosen identifier (index_column) or the DataFrame index
        base_out = pd.DataFrame(index=df.index)
        if index_column and index_column in df.columns:
            base_out[index_column] = df[index_column].values
        else:
            base_out['index'] = df.index
        result_frames = [base_out]
        for col in num_cols:
            sub_df = df[[col]].copy()
            # prepare
            imputer = SimpleImputer(strategy='median')
            X_imp = imputer.fit_transform(sub_df.values)
            scaler = RobustScaler()
            X = scaler.fit_transform(X_imp)
            # fit
            results = _fit_models(X)
            best = _pick_best(results)
            r = results[best]
            # include original value of this column along with flags and scores
            pred = pd.DataFrame({
                col: df[col].values,
                f'{col}_is_anomaly': r['labels'],
                f'{col}_score': r['scores']
            }, index=df.index)
            result_frames.append(pred)

            summary_rows.append({
                'column': col,
                'best_model': best,
                'silhouette': r['silhouette'],
                'calinski_harabasz': r['calinski_harabasz']
            })
        # aggregate
        summary_df = pd.DataFrame(summary_rows)
        out_summary = op.join(output_folder, 'anomaly_per_column_results.xlsx')
        with pd.ExcelWriter(out_summary, engine='openpyxl') as w:
            summary_df.to_excel(w, sheet_name='summary', index=False)
        outputs.append(op.basename(out_summary))

        combined = pd.concat(result_frames, axis=1)
        combined_out = op.join(output_folder, 'anomalies_per_column.csv')
        # Write without DataFrame index; identifier column already included
        combined.reset_index(drop=True, inplace=True) if 'index' in combined.columns else None
        combined.to_csv(combined_out, index=False)
        outputs.append(op.basename(combined_out))

        # For per-column mode, we do not export a single model; users may rerun for a chosen column.
        num_models = len(num_cols) * 6
        return summary_df, outputs, num_models

    # Default: mode == 'all' => multivariate detection
    num_df, X, imputer, scaler, cols = _prepare_numeric_matrix(df, fields)
    results = _fit_models(X)
    best = _pick_best(results)
    r = results[best]

    # Save predictions merged with original data
    out_df = num_df.copy()
    # include selected index/identifier column if provided
    if index_column and index_column in df.columns:
        # assign then move as first column
        out_df[index_column] = df[index_column].values
        ordered_cols = [index_column] + [c for c in out_df.columns if c != index_column]
        out_df = out_df[ordered_cols]
    out_df['is_anomaly'] = r['labels']
    out_df['anomaly_score'] = r['scores']
    out_file = op.join(output_folder, 'anomalies.csv')
    out_df.to_csv(out_file, index=False)
    outputs.append(op.basename(out_file))

    # Save summary
    summary_df = pd.DataFrame([
        {'model': name, 'silhouette': res['silhouette'], 'calinski_harabasz': res['calinski_harabasz']}
        for name, res in results.items()
    ]).sort_values(['silhouette', 'calinski_harabasz'], ascending=[False, False])
    out_summary = op.join(output_folder, 'anomaly_results.xlsx')
    with pd.ExcelWriter(out_summary, engine='openpyxl') as w:
        summary_df.to_excel(w, sheet_name='results', index=False)
    outputs.append(op.basename(out_summary))

    # Persist artifacts for deployment
    joblib.dump(imputer, op.join(output_folder, 'imputer.pkl'))
    joblib.dump(scaler, op.join(output_folder, 'scaler.pkl'))
    joblib.dump(r['estimator'], op.join(output_folder, 'anomaly_model.pkl'))
    outputs.extend(['imputer.pkl', 'scaler.pkl', 'anomaly_model.pkl'])

    # Write a simple deployment script next to artifacts
    try:
        dep_path = op.join(output_folder, 'deployment_script_anomaly_numeric.py')
        with open(dep_path, 'w', encoding='utf-8') as f:
            f.write(DEPLOYMENT_SCRIPT_CONTENT)
        outputs.append('deployment_script_anomaly_numeric.py')
    except Exception:
        pass

    num_models = len(results)
    return summary_df, outputs, num_models


DEPLOYMENT_SCRIPT_CONTENT = r"""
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
"""
