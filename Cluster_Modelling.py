import os
import pandas as pd
import numpy as np
import time
import logging
import traceback
from log_util import setup_logger, remove_logger
from preprocess import TextPreprocess
from embeddings import TextEmbeddings
from modelling import ClusterModel
from output import ClusterOutput
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

def apply_variance_threshold(X, threshold=0.001):
    """Apply variance threshold feature selection to array-like X."""
    selector = VarianceThreshold(threshold=threshold)
    try:
        reduced_data = selector.fit_transform(X)
    except ValueError as e:
        # handle case where no feature meets threshold by returning original X
        logging.warning(f"VarianceThreshold raised ValueError: {e}. Returning original data.")
        reduced_data = X
    return reduced_data

def clustering_process(file, fields, output_folder):
    start_time = time.time()
    logging.info(f"Starting clustering process for file: {file}")

    processing_logger = {
        "process_complete": False,
        "less_than_30sample_before_preprocessing": False,
        "Less_than_30sample_after_preprocessing": False,
        "preprocessing_complete": False
    }

    def apply_clustering_methods(df, results, reduced_embeddings, clusterer):
        """Call ClusterModel methods (KMeans / agglomerative / dbscan / affinity) on reduced_embeddings."""
        # choose algorithm(s) based on dataset size
        if len(df) >= 1000:
            df, results = clusterer.KMeans(df, results, DM="", reduced_embeddings=reduced_embeddings, min= min_clusters, max=max_clusters)
        else:
            df, results = clusterer.agglomerative_clustering(df, results, DM="", reduced_embeddings=reduced_embeddings, min=min_clusters, max=max_clusters)
            df, results = clusterer.dbscan(df, results, DM="", reduced_embeddings=reduced_embeddings, eps=0.5, min_samples=5)
            df, results = clusterer.affinity_propagation(df, results, DM="", reduced_embeddings=reduced_embeddings)
        return df, results

    pd.set_option('display.max_columns', None)
    _, file_extension = os.path.splitext(file)
    if file_extension == '.csv':
        Data = pd.read_csv(file)
    elif file_extension in ('.xlsx', '.xls'):
        Data = pd.read_excel(file)
    else:
        logging.error(f"Unsupported file format: {file_extension}")
        return None, None, 0, processing_logger

    # create concatenated field
    Data["concatenated_fields"] = Data[fields].astype(str).agg(" ".join, axis=1)

    if len(Data) < 30:
        processing_logger["less_than_30sample_before_preprocessing"] = True
        logging.warning("Less than 30 samples before preprocessing. Exiting process.")
        return None, None, 0, processing_logger

    # Text preprocessing - use TextPreprocess.preprocess_text to create 'Cleaned_data'
    preprocess = TextPreprocess()
    selected_columns = []
    Data = preprocess.preprocess_text(Data, "concatenated_fields", selected_columns)

    if Data.empty:
        processing_logger["Data is empty after preprocessing"] = True
        raise ValueError("Data is empty after preprocessing. Exiting process.")

    if len(Data) < 30:
        processing_logger["Less_than_30sample_after_preprocessing"] = True
        logging.warning("Less than 30 samples after preprocessing. Exiting process.")
        return None, None, 0, processing_logger

    processing_logger["preprocessing_complete"] = True

    Results = pd.DataFrame(columns=["Model Name", "Silhouette Score", "Calinski Harabasz Score", "Davies Bouldin Score", "skew_flag"])

    embeddings = TextEmbeddings()
    embeddings.set_output_folder(output_folder)

    batch_size = 1000
    clusterer = ClusterModel()
    min_clusters = 2
    max_clusters = 15

    # If very large, compute TFIDF in batches and run clustering on reduced features
    if len(Data) > batch_size:
        logging.info(f"Data has more than {batch_size} rows, processing in batches.")
        X_Vector_TFIDF = embeddings.embeddings_tfidf(Data['Cleaned_data'].values)
        X_Vector_TFIDF = np.asarray(X_Vector_TFIDF)
        X_Vector_TFIDF = apply_variance_threshold(X_Vector_TFIDF, threshold=0.001)
        Data, Results = apply_clustering_methods(Data, Results, X_Vector_TFIDF, clusterer)

    # Dense TF-IDF for full data path
    vectorized_docs = embeddings.embeddings_tfidf(Data['Cleaned_data'].values)
    vectorized_docs = np.asarray(vectorized_docs)

    if np.isnan(vectorized_docs).any():
        logging.error("NaN values found in vectorized documents. Exiting process.")
        return None, None, 0, processing_logger

    imputer = SimpleImputer()
    vectorized_docs = imputer.fit_transform(vectorized_docs)

    if np.isnan(vectorized_docs).any():
        logging.error("NaN values found after imputation. Exiting process.")
        return None, None, 0, processing_logger

    vectorized_docs = apply_variance_threshold(vectorized_docs, threshold=0.001)

    if np.isnan(vectorized_docs).any():
        logging.error("NaN values found after variance thresholding. Exiting process.")
        return None, None, 0, processing_logger

    # BERT embeddings and clustering
    bert_embeddings = embeddings.embeddings_bert(Data['Cleaned_data'].values)
    bert_embeddings = np.asarray(bert_embeddings)

    Data, Results = apply_clustering_methods(Data, Results, bert_embeddings, clusterer)

    # compute skew flag counts (as proportion of models marked skew_flag == 1)
    if "skew_flag" in Results.columns and len(Results) > 0:
        skew_flag_count = Results['skew_flag'].value_counts(normalize=True)
        proportion_skew = float(skew_flag_count.get(1, 0.0))
        # If more than half of models are skewed, drop those models
        if proportion_skew > 0.5:
            models_to_drop = Results[Results['skew_flag'] == 1].shape[0]
            Results = Results[Results['skew_flag'] != 1]
        else:
            models_to_drop = 0
    else:
        models_to_drop = 0

    if 'skew_flag' in Results.columns:
        Results = Results.drop(columns=['skew_flag'])

    output = ClusterOutput()
    output_result_file = os.path.join(output_folder, "clustering_Results.xlsx")
    # generate_clustering_output expects (data, results, output_result_file, fields)
    summary = output.generate_clustering_output(Data, Results, output_result_file, fields)

    preprocessed_file_path = os.path.join(output_folder, "clustering_Preprocessed_Data.csv")
    Data.to_csv(preprocessed_file_path, index=False)

    customer_files = [output_result_file, preprocessed_file_path]
    end_time = time.time()
    processing_logger["process_complete"] = True
    logging.info(f"Clustering process finished in {end_time - start_time:.2f} seconds.")
    return summary, customer_files, len(Results), processing_logger
