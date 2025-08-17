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
from scipy import sparse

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

    def apply_clustering_methods(df, results, reduced_embeddings, clusterer, name_suffix=""):
        """Call ClusterModel methods (KMeans / agglomerative / dbscan / affinity) on reduced_embeddings for all dataset sizes."""
        # Run all supported algorithms; each method has internal safeguards for small n and shape
        df, results = clusterer.KMeans(df, results, DM="", reduced_embeddings=reduced_embeddings, min_k=min_clusters, max_k=max_clusters, name_suffix=name_suffix)
        df, results = clusterer.agglomerative_clustering(df, results, DM="", reduced_embeddings=reduced_embeddings, name_suffix=name_suffix)
        df, results = clusterer.dbscan(df, results, DM="", reduced_embeddings=reduced_embeddings, min_samples=5, name_suffix=name_suffix)
        df, results = clusterer.affinity_propagation(df, results, DM="", reduced_embeddings=reduced_embeddings, name_suffix=name_suffix)
        return df, results

    pd.set_option('display.max_columns', None)
    # ensure output folder exists so we can always write debug files
    try:
        os.makedirs(output_folder, exist_ok=True)
    except Exception:
        logging.warning(f"Could not create output folder: {output_folder}")

    # Wrap the main processing to capture unexpected exceptions and return a useful summary
    _, file_extension = os.path.splitext(file)
    if file_extension == '.csv':
        Data = pd.read_csv(file)
    elif file_extension in ('.xlsx', '.xls'):
        Data = pd.read_excel(file)
    else:
        logging.error(f"Unsupported file format: {file_extension}")
        summary = pd.DataFrame({"error": [f"Unsupported file format: {file_extension}"]})
        return summary, [], 0, processing_logger

    # create concatenated field
    Data["concatenated_fields"] = Data[fields].astype(str).agg(" ".join, axis=1)

    if len(Data) < 30:
        processing_logger["less_than_30sample_before_preprocessing"] = True
        logging.warning("Less than 30 samples before preprocessing. Exiting process.")
        summary = pd.DataFrame({"message": ["Less than 30 samples before preprocessing"]})
        return summary, [], 0, processing_logger

    # Text preprocessing - use TextPreprocess.preprocess_text to create 'Cleaned_data'
    preprocess = TextPreprocess()
    selected_columns = []
    Data = preprocess.preprocess_text(Data, "concatenated_fields", selected_columns)

    if Data.empty:
        processing_logger["Data is empty after preprocessing"] = True
        logging.warning("Data is empty after preprocessing. Exiting process.")
        summary = pd.DataFrame({"error": ["Data is empty after preprocessing"]})
        return summary, [], 0, processing_logger

    if len(Data) < 30:
        processing_logger["Less_than_30sample_after_preprocessing"] = True
        logging.warning("Less than 30 samples after preprocessing. Exiting process.")
        summary = pd.DataFrame({"message": ["Less than 30 samples after preprocessing"]})
        return summary, [], 0, processing_logger

    processing_logger["preprocessing_complete"] = True

    Results = pd.DataFrame(columns=["Model Name", "Silhouette Score", "Calinski Harabasz Score", "Davies Bouldin Score", "skew_flag", "Number of Clusters"])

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

    # If embeddings() returned a list/ndarray of row vectors (dense or sparse rows),
    # stack into a single matrix. If elements are sparse, vstack into a CSR matrix.
    if isinstance(vectorized_docs, list) or (isinstance(vectorized_docs, np.ndarray) and getattr(vectorized_docs, 'dtype', None) == object):
        # detect whether elements are sparse
        first_elem = None
        try:
            first_elem = vectorized_docs[0]
        except Exception:
            first_elem = None

        if first_elem is not None and sparse.issparse(first_elem):
            # stack list of sparse row vectors into a single sparse matrix
            try:
                vectorized_docs = sparse.vstack(vectorized_docs).tocsr()
            except Exception as e:
                logging.error(f"Failed to stack sparse TF-IDF rows: {e}")
                raise
        else:
            # try to stack sequences into a dense 2D array
            try:
                vectorized_docs = np.vstack(vectorized_docs)
            except Exception:
                # fallback to converting directly to ndarray (may still be object dtype)
                vectorized_docs = np.asarray(vectorized_docs)

    # Now vectorized_docs is either a scipy sparse matrix or a dense ndarray
    if sparse.issparse(vectorized_docs):
        # replace NaNs in the sparse data buffer with 0.0 (SimpleImputer doesn't accept sparse)
        if np.isnan(vectorized_docs.data).any():
            logging.warning("NaNs found in sparse TF-IDF data; replacing NaNs with 0.0 in sparse data buffer.")
            vectorized_docs.data = np.nan_to_num(vectorized_docs.data, nan=0.0)
        # leave sparse as-is for VarianceThreshold (it supports sparse input)
    else:
        # ensure numeric dense array
        arr = np.asarray(vectorized_docs)
        if arr.dtype == object:
            # try coercing elements to numeric rows
            try:
                arr = arr.astype(float)
            except Exception:
                # Attempt row-wise coercion, otherwise return a clear error summary
                try:
                    arr = np.array([np.asarray(r, dtype=float) for r in arr])
                except Exception as e:
                    logging.error(f"vectorized_docs contains non-numeric values that cannot be coerced to float: {e}")
                    summary = pd.DataFrame({"error": ["vectorized_docs contains non-numeric values that cannot be coerced to float"]})
                    return summary, [], 0, processing_logger
        vectorized_docs = arr

        # impute numeric NaNs in dense arrays
        if np.isnan(vectorized_docs).any():
            imputer = SimpleImputer()
            try:
                vectorized_docs = imputer.fit_transform(vectorized_docs)
            except Exception as e:
                logging.error(f"Imputation failed on dense TF-IDF: {e}")
                summary = pd.DataFrame({"error": [f"Imputation failed: {e}"]})
                return summary, [], 0, processing_logger
            if np.isnan(vectorized_docs).any():
                logging.error("NaN values found after imputation. Exiting process.")
                summary = pd.DataFrame({"error": ["NaN values remain after imputation"]})
                return summary, [], 0, processing_logger

    vectorized_docs = apply_variance_threshold(vectorized_docs, threshold=0.001)

    # Ensure vectorized_docs is numeric (or sparse) before calling np.isnan
    if sparse.issparse(vectorized_docs):
        # For sparse, check and fix NaNs in the data buffer
        if np.isnan(vectorized_docs.data).any():
            logging.warning("NaNs found in sparse TF-IDF after variance thresholding; replacing NaNs with 0.0.")
            vectorized_docs.data = np.nan_to_num(vectorized_docs.data, nan=0.0)
    else:
        arr = np.asarray(vectorized_docs)
        # If object dtype, attempt safe coercion to float
        if arr.dtype == object:
            try:
                arr = arr.astype(float)
            except Exception:
                try:
                    # try converting each row/element to numeric array
                    arr = np.array([np.asarray(r, dtype=float) for r in arr])
                except Exception as e:
                    logging.error(f"vectorized_docs contains non-numeric values that cannot be coerced to float: {e}")
                    return None, None, 0, processing_logger
        # Now arr should be numeric; impute any remaining NaNs
        if np.isnan(arr).any():
            imputer = SimpleImputer()
            try:
                arr = imputer.fit_transform(arr)
            except Exception as e:
                logging.error(f"Imputation failed on dense TF-IDF: {e}")
                summary = pd.DataFrame({"error": [f"Imputation failed: {e}"]})
                return summary, [], 0, processing_logger
            if np.isnan(arr).any():
                logging.error("NaN values found after imputation. Exiting process.")
                summary = pd.DataFrame({"error": ["NaN values remain after imputation"]})
                return summary, [], 0, processing_logger
        vectorized_docs = arr

    # TF-IDF embeddings and clustering
    logging.info("Applying clustering methods to TF-IDF embeddings.")
    Data, Results = apply_clustering_methods(Data, Results, vectorized_docs, clusterer, name_suffix='[TFIDF]')

    # BERT embeddings and clustering
    logging.info("Applying clustering methods to BERT embeddings.")
    bert_embeddings = embeddings.embeddings_bert(Data['Cleaned_data'].values)
    bert_embeddings = np.asarray(bert_embeddings)

    Data, Results = apply_clustering_methods(Data, Results, bert_embeddings, clusterer, name_suffix='[BERT]')

    # Word2Vec embeddings and clustering
    try:
        logging.info("Applying clustering methods to Word2Vec embeddings.")
        w2v_embeddings = embeddings.embeddings_word2vec(Data['Cleaned_data'].values)
        w2v_embeddings = np.asarray(w2v_embeddings)
        Data, Results = apply_clustering_methods(Data, Results, w2v_embeddings, clusterer, name_suffix='[W2V]')
    except Exception as e:
        logging.warning(f"Word2Vec embeddings failed or not available: {e}")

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

    total_models_evaluated = len(Results)
    logging.info(f"Total models evaluated: {total_models_evaluated}")

    # Normalize scores and select best models
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    
    # Work on a copy to avoid SettingWithCopyWarning
    temp_results = Results.dropna(subset=['Silhouette Score', 'Calinski Harabasz Score', 'Davies Bouldin Score']).copy()
    
    summary = pd.DataFrame()
    if not temp_results.empty:
        # Invert Davies-Bouldin as lower is better.
        davies_scores = temp_results['Davies Bouldin Score']
        if davies_scores.max() > 0:
             # Avoid division by zero if all scores are 0 or NaN
            temp_results['Davies Bouldin Score Inverted'] = 1 - (davies_scores / davies_scores.max())
        else:
            temp_results['Davies Bouldin Score Inverted'] = 0.5 # Neutral value

        scores_to_normalize = ['Silhouette Score', 'Calinski Harabasz Score', 'Davies Bouldin Score Inverted']
        temp_results[scores_to_normalize] = scaler.fit_transform(temp_results[scores_to_normalize])
        
        # Combine scores
        temp_results['Combined Score'] = temp_results[scores_to_normalize].mean(axis=1)
        
        # Get top 3 models
        summary = temp_results.nlargest(3, 'Combined Score')

    # Prepare a UI-friendly summary: hide internal-only columns
    display_summary = summary.drop(columns=['Davies Bouldin Score Inverted', 'Combined Score'], errors='ignore') if not summary.empty else summary

    output = ClusterOutput()
    output_result_file = os.path.join(output_folder, "clustering_Results.xlsx")
    
    try:
        # Pass the top models dataframe (UI-friendly) to excel output
        output.generate_clustering_output(Data, display_summary, output_result_file, fields)
    except Exception as e:
        logging.error(f"Failed to write clustering results Excel: {e}")

    preprocessed_file_path = os.path.join(output_folder, "clustering_Preprocessed_Data.csv")
    try:
        Data.to_csv(preprocessed_file_path, index=False)
    except Exception as e:
        logging.error(f"Failed to write preprocessed CSV: {e}")

    customer_files = []
    for p in (output_result_file, preprocessed_file_path):
        if os.path.exists(p):
            customer_files.append(p)

    end_time = time.time()
    processing_logger["process_complete"] = True
    logging.info(f"Clustering process finished in {end_time - start_time:.2f} seconds.")
    
    # Return top 3 models as summary (UI-friendly), but the total count of models evaluated
    return display_summary, customer_files, total_models_evaluated, processing_logger
    # end of clustering_process
