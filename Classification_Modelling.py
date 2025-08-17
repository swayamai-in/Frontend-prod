import os
import time
import logging
import joblib
import pandas as pd

from log_utils import setup_logging
from utils import copy_deployment_collaterals
from preprocess import TextPreprocess
from embeddings import TextEmbeddings
from class_label import LabelTransform
from modelling import Classification
from output import ClassificationOutput
from sklearn.model_selection import train_test_split

logging.getLogger(__name__)

def classification_process(file, fields, label, output_folder):
    start_time = time.time()
    logging.info("Starting classification process...")
    summary = None
    customer_files = []
    num_models = 0

    processing_logger = {
        "number_of_classes_atleast2": True,
        "process_complete": False,
        "class_with_lessthan_30sample_before_preprocessing": False,
        "classes_dropped_before_preprocessing": {},
        "preprocessing_complete": False,
        "class_with_lessthan_30sample_post_preprocessing": False,
        "classes_dropped_post_preprocessing": {},
        "dupliccate_input_rows_dropped": 0,
    }

    pd.set_option('display.max_columns', None)
    _, file_extension = os.path.splitext(file)
    if file_extension == ".csv":
        df = pd.read_csv(file)
    elif file_extension in [".xls", ".xlsx"]:
        df = pd.read_excel(file)
    else:
        raise ValueError("Unsupported file type")

    # Fix: use df variable (was Date / Data typos)
    num_rows = df.shape[0]

    # concatenate specified text fields
    df["concatendated_fields"] = df[fields].astype(str).agg(' '.join, axis=1)
    df = df.drop_duplicates(subset=['concatendated_fields', label])
    processing_logger["dupliccate_input_rows_dropped"] = num_rows - df.shape[0]

    if df[label].nunique() < 2:
        processing_logger["number_of_classes_atleast2"] = False
        logging.error("Need at least 2 classes")
        return None

    value_counts = df[label].value_counts()
    filtered_value_counts = value_counts[value_counts < 30]

    if filtered_value_counts.any():
        processing_logger["class_with_lessthan_30sample_before_preprocessing"] = True
        processing_logger["classes_dropped_before_preprocessing"] = filtered_value_counts.to_dict()
        # continue but warn

    if df[label].nunique() < 2:
        processing_logger["number_of_classes_atleast2"] = False
        logging.error("Need at least 2 classes after filtering")
        return None

    num_rows = df.shape[0]
    text_preproc = TextPreprocess()  # class in preprocess.py
    selected_columns = [label]
    df = text_preproc.preprocess_text(df, 'concatendated_fields', selected_columns)
    processing_logger["preprocessing_complete"] = True

    # drop duplicates after preprocessing
    df = df.drop_duplicates(subset=['Cleaned_data', label])
    processing_logger["num_rows_dropped_in_preprocessing"] = num_rows - df.shape[0]

    value_counts = df[label].value_counts()
    filtered_value_counts = value_counts[value_counts < 30]

    if filtered_value_counts.any():
        processing_logger["class_with_lessthan_30sample_post_preprocessing"] = True
        processing_logger["classes_dropped_post_preprocessing"] = filtered_value_counts.to_dict()

    if df[label].nunique() < 2:
        processing_logger["number_of_classes_atleast2"] = False
        logging.error("Need at least 2 classes after preprocessing")
        return None

    # label encoding
    label_pkl_file_name = "label_encoder.pkl"
    label_transform = LabelTransform()
    label_transform.set_output_folder(output_folder)
    df = label_transform.encode_labels(df, label, label_pkl_file_name)
    class_names = list(label_transform.label_encoder.classes_)

    # Prepare training/testing data
    X = df[[*fields, "Cleaned_data"]]
    y = df["label_col_encoded"]
    # stratify if possible
    stratify = y if y.nunique() > 1 and all(y.value_counts() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)

    embeddings = TextEmbeddings()
    embeddings.set_output_folder(output_folder)

    # TF-IDF sparse + SVD reduction
    tfidf_sparse_train = embeddings.embeddings_tfidf(X_train["Cleaned_data"], ngram=1, sparse_return=True, max_features=200000, min_df=2, max_df=0.95)
    tfidf_sparse_test = embeddings.embeddings_tfidf_test_data(X_test["Cleaned_data"], sparse_return=True)

    # choose components adaptively
    n_comps = 300
    try:
        X_train_svd = embeddings.svd_fit(tfidf_sparse_train, n_components=n_comps)
        X_test_svd = embeddings.svd_transform(tfidf_sparse_test)
    except Exception as e:
        logging.warning("SVD failed; falling back to dense TF-IDF: %s", e)
        X_train_svd = tfidf_sparse_train.toarray()
        X_test_svd = tfidf_sparse_test.toarray()

    # Results DataFrames
    Results = pd.DataFrame(columns=[
        "Model Name", "params",
        "mean_test_accuracy", "mean_test_f1_weighted",
        "mean_test_precision_weighted", "mean_test_recall_weighted"
    ])

    validation_Results = pd.DataFrame(columns=[
        "Model Name", "params",
        "validation_accuracy", "validation_f1_weighted",
        "validation_precision_weighted", "validation_recall_weighted",
        "validation_average_score"
    ])

    modelling = Classification()
    modelling.set_output_folder(output_folder)

    # Train models on SVD-reduced TF-IDF
    eval_models = []
    try:
        Results, validation_Results = modelling.logistic_regression(
            X_train_svd, y_train.values, X_test_svd, y_test.values,
            Results, validation_Results, model_name="Logistic_TFIDF_SVD")
        eval_models.append("Logistic_TFIDF_SVD")

        Results, validation_Results = modelling.support_vector_machine(
            X_train_svd, y_train.values, X_test_svd, y_test.values,
            Results, validation_Results, model_name="SVM_TFIDF_SVD")
        eval_models.append("SVM_TFIDF_SVD")

        Results, validation_Results = modelling.random_forest_classifier(
            X_train_svd, y_train.values, X_test_svd, y_test.values,
            Results, validation_Results, model_name="RF_TFIDF_SVD")
        eval_models.append("RF_TFIDF_SVD")

        # Optional: XGBoost on SVD features
        Results, validation_Results = modelling.xgboost_classifier(
            X_train_svd, y_train.values, X_test_svd, y_test.values,
            Results, validation_Results, model_name="XGB_TFIDF_SVD")
        eval_models.append("XGB_TFIDF_SVD")
    except Exception as e:
        logging.exception("Model training failed: %s", e)

    # Build eval details for confusion matrices and per-class metrics
    eval_details = []
    for name in eval_models:
        model_path = os.path.join(output_folder, f"{name.replace(' ','_')}_model.pkl")
        if not os.path.exists(model_path):
            continue
        try:
            model = joblib.load(model_path)
            y_pred = model.predict(X_test_svd)
            eval_details.append({
                "model_name": name,
                "y_true": y_test.values,
                "y_pred": y_pred
            })
        except Exception as e:
            logging.warning("Prediction failed for %s: %s", name, e)

    # Save outputs (excel) with confusion matrices and per-class metrics
    outputter = ClassificationOutput()
    os.makedirs(output_folder, exist_ok=True)
    out_file = os.path.join(output_folder, 'classification_results.xlsx')
    outputter.generate_classification_excel_output(
        Results, validation_Results, out_file,
        eval_details=eval_details,
        class_names=class_names
    )

    # Collect downloadable outputs
    customer_files = [os.path.basename(out_file)]

    # Sample prediction file using best available model (first in list)
    try:
        sample_prediction_file_name = 'sample_predictions.csv'
        if eval_models:
            last_model_file = f"{eval_models[0].replace(' ','_')}_model.pkl"
            outputter.generate_test_prediction_excel(
                X_test.reset_index(drop=True),
                'tfidf_svd',
                last_model_file,
                None,
                label_pkl_file_name,
                embeddings,
                [*fields, 'Cleaned_data'],
                label,
                output_folder,
                sample_prediction_file_name
            )
            customer_files.append(sample_prediction_file_name)
    except Exception as e:
        logging.warning("Could not produce sample predictions: %s", e)

    processing_logger["process_complete"] = True
    processing_logger["time_taken_sec"] = time.time() - start_time
    # Return a tuple so the Flask UI can normalize it
    return Results, customer_files, len(eval_models), processing_logger

if __name__ == "__main__":
    # quick local run example (adjust paths/fields)
    logging.basicConfig(level=logging.INFO)
    # classification_process('data.csv', ['text_column'], 'label', 'output')
    pass


