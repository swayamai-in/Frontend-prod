import os
import pandas as pd
import time
import logging
import traceback

from log_util import setup_logger, remove_logger
from preprocess import FeaturePreprocess
from modelling import ClusterModel
from output import ClusterOutput
import numpy as np
from sklearn.preprocessing import normalize

def non_nlp_clustering_process(file, fields, output_folder):
    start_time = time.time()
    feature_importance = None

    processing_logger = {
        "process_complete": False,
        "text_columns_dropped": [],
        "features_used_in_modelling": [],
        "preprocessing_complete": False
    }

    pd.set_option('display.max_columns', None)

    _, file_extension = os.path.splitext(file)
    if file_extension == '.csv':
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    # Select required fields and drop rows missing those fields
    data = df[list(fields)].copy()
    data = data.dropna(subset=list(fields)).reset_index(drop=True)

    preprocess = FeaturePreprocess()
    # preprocess_features returns (data, textual_cols, datetime_cols, string_to_num_cols, categorical_cols_encoded, numerical_cols_scaled)
    data_processed, textual_cols, datetime_cols, string_to_num_cols, categorical_cols_encoded, numerical_cols_scaled = preprocess.preprocess_features(data)

    # Save encodings/imputer/scaler artifacts
    encoding_pkl_file_name = 'encoding.pkl'
    imputer_pkl_file_name = 'imputer.pkl'
    scaler_pkl_file_name = 'scaler.pkl'
    encoding_pkl_file = os.path.join(output_folder, encoding_pkl_file_name)
    imputer_pkl_file = os.path.join(output_folder, imputer_pkl_file_name)
    scaler_pkl_file = os.path.join(output_folder, scaler_pkl_file_name)
    preprocess.save_encodings(encoding_pkl_file, imputer_pkl_file, scaler_pkl_file)

    # Build numerical feature matrix: use all numeric columns in processed data
    # (includes original numeric and frequency-encoded categoricals)
    data_numeric = data_processed.copy()
    numeric_cols = data_numeric.select_dtypes(include='number').columns.tolist()
    if not numeric_cols:
        # attempt to coerce object columns to numeric (best-effort)
        dn = data_numeric.copy()
        for c in dn.columns:
            if dn[c].dtype == object:
                try:
                    dn[c] = pd.to_numeric(dn[c], errors='coerce')
                except Exception:
                    pass
        data_numeric = dn
        numeric_cols = data_numeric.select_dtypes(include='number').columns.tolist()

    if not numeric_cols:
        raise ValueError("No numeric features available for non-NLP clustering after preprocessing and encoding.")

    X = data_numeric[numeric_cols].values

    Results = pd.DataFrame(columns=["Model Name", "Silhouette Score", "Calinski Harabasz Score", "Davies Bouldin Score", "skew_flag", "Number of Clusters"])

    modelling = ClusterModel()
    try:
        modelling.set_output_folder(output_folder)
    except Exception:
        pass

    min_clusters = 2
    max_clusters = 12

    # Call clustering routines with numeric matrix
    # L2 normalize numeric features for cosine-friendly behavior
    Xn = normalize(np.asarray(X), norm='l2')
    data_clustered, Results = modelling.KMeans(df=data_processed, results=Results, DM="", reduced_embeddings=Xn, min_k=min_clusters, max_k=max_clusters, name_suffix="[NUM]")
    data_clustered, Results = modelling.dbscan(df=data_clustered, results=Results, DM="", reduced_embeddings=Xn, min_samples=5, name_suffix="[NUM]")
    data_clustered, Results = modelling.agglomerative_clustering(df=data_clustered, results=Results, DM="", reduced_embeddings=Xn, name_suffix="[NUM]")
    data_clustered, Results = modelling.affinity_propagation(df=data_clustered, results=Results, DM="", reduced_embeddings=Xn, name_suffix="[NUM]")

    # Results already aligned to Cluster_Modelling's expected schema

    # Drop skewed models if majority are skewed
    if "skew_flag" in Results.columns and len(Results) > 0:
        prop_skew = Results['skew_flag'].value_counts(normalize=True).get(1, 0.0)
        if prop_skew > 0.5:
            Results = Results[Results['skew_flag'] != 1]

    if 'skew_flag' in Results.columns:
        Results = Results.drop(columns=['skew_flag'])

    output = ClusterOutput()

    output_preprocess_file = "clustering_preprocess.xlsx"
    output_file = "modelling_output.xlsx"
    output_preprocess_file_path = os.path.join(output_folder, output_preprocess_file)
    output_file_path = os.path.join(output_folder, output_file)

    # Build features list as numeric column names actually used
    features = list(numeric_cols)

    # Generate clustering output (ClusterOutput expects (data, results, output_result_file, fields)).
    # The generate_clustering_output method writes the Excel file but returns None, so return Results for the UI.
    output.generate_clustering_output(data_clustered, Results, output_preprocess_file_path, list(fields))
    try:
        summary = Results.copy()
    except Exception:
        try:
            summary = output.get_summary(Results)
        except Exception:
            summary = Results

    # Get best model name and compute feature importance (use Results if summary is not a DF)
    best_model_name = None
    try:
        if hasattr(summary, 'empty') and not summary.empty and 'Model Name' in summary.columns:
            best_model_name = summary.iloc[0].get('Model Name')
    except Exception:
        pass

    model_pkl_filename, feature_importance = None, None
    if best_model_name:
        res = output.get_model_and_feature_importance(best_model_name, X, features, output_folder)
        if isinstance(res, (list, tuple)) and len(res) == 2:
            model_pkl_filename, feature_importance = res  # type: ignore[misc]

    # Return the actual files written to output_folder so downloads work
    customer_files = [os.path.basename(output_preprocess_file_path)]
    # if there is an extra intended output file, include it if it exists
    if os.path.exists(os.path.join(output_folder, output_file)):
        customer_files.append(output_file)

    end_time = time.time()
    processing_logger["process_complete"] = True
    processing_logger["features_used_in_modelling"] = features
    processing_logger["preprocessing_complete"] = True

    # Normalized return order: (summary, customer_files, num_models, processing_logger)
    return summary, customer_files, len(Results), processing_logger

