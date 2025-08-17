import os
import pandas as pd
import time
import logging
import traceback

from log_util import setup_logger, remove_logger
from preprocess import FeaturePreprocess
from modelling import ClusterModel
from output import ClusterOutput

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

    # Drop textual columns before clustering (non-NLP)
    if textual_cols:
        data_numeric = data_processed.drop(columns=textual_cols, errors='ignore').reset_index(drop=True)
        processing_logger["text_columns_dropped"] = textual_cols
    else:
        data_numeric = data_processed.copy()

    # Build numerical feature matrix from scaled columns returned by preprocess
    if numerical_cols_scaled:
        numeric_cols = list(numerical_cols_scaled.keys())  # scaled column names like "col_scaled"
        X = data_numeric[numeric_cols].values
    else:
        # If no numeric columns returned, try all numeric cols in dataframe
        numeric_cols = data_numeric.select_dtypes(include='number').columns.tolist()
        X = data_numeric[numeric_cols].values if numeric_cols else None

    if X is None or X.size == 0:
        raise ValueError("No numeric features available for non-NLP clustering.")

    Results = pd.DataFrame(columns=["Model", "CH_Score", "SH_Score", "DB_Score", "Skew_Flag"])

    modelling = ClusterModel()

    min_clusters = 2
    max_clusters = 12

    # Call clustering routines with numeric matrix
    data_clustered, Results = modelling.KMeans(Data=data_processed, Results=Results, DM="", reduced_embeddings=X, min=min_clusters, max=max_clusters)
    data_clustered, Results = modelling.dbscan(Data=data_clustered, Results=Results, DM="", reduced_embeddings=X, eps=0.5, min_samples=5)
    data_clustered, Results = modelling.agglomerative_clustering(Data=data_clustered, Results=Results, DM="", reduced_embeddings=X, min=min_clusters, max=max_clusters)
    data_clustered, Results = modelling.affinity_propagation(Data=data_clustered, Results=Results, DM="", reduced_embeddings=X)

    # Normalise/align result column names to the expectations of ClusterOutput.generate_clustering_output
    # modelling produced columns: "Model","CH_Score","SH_Score","DB_Score","Skew_Flag"
    Results = Results.rename(columns={
        "Model": "Model Name",
        "CH_Score": "calinski_harabasz_score",
        "SH_Score": "silhouette_score",
        "DB_Score": "davies_bouldin_score",
        "Skew_Flag": "skew_flag"
    })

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

    # Build features list (original column names corresponding to scaled cols)
    features = []
    for scaled_col, orig_col in numerical_cols_scaled.items():
        # stored mapping in preprocess: {scaled_col: original_col}
        features.append(orig_col)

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
        if res:
            try:
                model_pkl_filename, feature_importance = res
            except Exception:
                # unexpected shape, ignore
                model_pkl_filename, feature_importance = None, None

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

