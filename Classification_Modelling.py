import os
import shutil
import pandas as pd
import time
import configparser
import logging
import traceback
from log_utils import setup_logging
from utils import copy_deployment_collaterals
from preprocess import TextPreprocess
from embeddings import TextEmbeddings
from class_label import LabelTransform
from modelling import Classification
from output import ClassificationOutput
from sklearn.model_selection import train_test_split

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
        raise ValueError(f"Unsupported file extension: {file_extension}")

    # Fix: use df variable (was Date / Data typos)
    num_rows = df.shape[0]

    # concatenate specified text fields
    df["concatendated_fields"] = df[fields].astype(str).agg(' '.join, axis=1)
    df = df.drop_duplicates(subset=['concatendated_fields', label])
    processing_logger["dupliccate_input_rows_dropped"] = num_rows - df.shape[0]

    if df[label].nunique() < 2:
        logging.error("Number of classes is less than 2. Cannot proceed with classification.")
        processing_logger["number_of_classes_atleast2"] = False
        return processing_logger, summary, customer_files, num_models

    value_counts = df[label].value_counts()
    filtered_value_counts = value_counts[value_counts < 30]

    if filtered_value_counts.any():
        values_to_drop = filtered_value_counts.index.tolist()
        df = df[~df[label].isin(values_to_drop)]
        processing_logger["class_with_lessthan_30sample_before_preprocessing"] = True
        processing_logger["classes_dropped_before_preprocessing"] = filtered_value_counts.to_dict()

    if df[label].nunique() < 2:
        logging.error("Number of classes is less than 2 after preprocessing. Cannot proceed with classification.")
        processing_logger["number_of_classes_atleast2"] = False
        return processing_logger, summary, customer_files, num_models

    num_rows = df.shape[0]
    text_preproc = TextPreprocess()  # class in [preprocess.py](preprocess.py)
    selected_columns = [label]
    # Fixed call: pass DataFrame and column name to TextPreprocess.preprocess_text
    df = text_preproc.preprocess_text(df, 'concatendated_fields', selected_columns)
    processing_logger["preprocessing_complete"] = True

    # drop duplicates after preprocessing, assign result (was using '-' operator)
    df = df.drop_duplicates(subset=['Cleaned_data', label])
    processing_logger["num_rows_dropped_in_preprocessing"] = num_rows - df.shape[0]

    value_counts = df[label].value_counts()
    filtered_value_counts = value_counts[value_counts < 30]

    if filtered_value_counts.any():
        values_to_drop = filtered_value_counts.index.tolist()
        df = df[~df[label].isin(values_to_drop)]
        processing_logger["class_with_lessthan_30sample_post_preprocessing"] = True
        processing_logger["classes_dropped_post_preprocessing"] = filtered_value_counts.to_dict()

    if df[label].nunique() < 2:
        logging.error("Number of classes is less than 2 after preprocessing. Cannot proceed with classification.")
        processing_logger["number_of_classes_atleast2"] = False
        return processing_logger, summary, customer_files, num_models

    # label encoding
    label_pkl_file_name = "label_encoder.pkl"
    label_transform = LabelTransform()  # class in [class_label.py](class_label.py)
    label_transform.set_output_folder(output_folder)
    df = label_transform.encode_labels(df, label, label_pkl_file_name)
    num_classes = df[label].nunique()

    # Prepare training/testing data
    X = df[[*fields, "Cleaned_data"]]
    y = df["label_col_encoded"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    embeddings = TextEmbeddings()  # class in [embeddings.py](embeddings.py)
    embeddings.set_output_folder(output_folder)

    # TF-IDF 1-gram
    tfidf_1gram_train = embeddings.embeddings_tfidf(X_train["Cleaned_data"], ngram=1)
    tfidf_1gram_test = embeddings.embeddings_tfidf_test_data(X_test["Cleaned_data"])

    # word2vec (note: embeddings expect tokenized inputs in some places; adjust upstream if needed)
    w2v_train = embeddings.embeddings_word2vec(X_train["Cleaned_data"])
    w2v_test = embeddings.embeddings_word2vec_test_data(X_test["Cleaned_data"])

    # BERT embeddings
    bert_train = embeddings.embeddings_bert(X_train["Cleaned_data"])
    bert_test = embeddings.embeddings_bert(X_test["Cleaned_data"])

    # Results DataFrames (keep simple)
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

    modelling = Classification()  # class in [modelling.py](modelling.py)
    modelling.set_output_folder(output_folder)

    # Fixed call order: X_train, y_train, X_test, y_test, Results, validation_Results, model_name=...
    Results, validation_Results = modelling.logistic_regression(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="LogisticRegression_tfidf1gram"
    )

    Results, validation_Results = modelling.logistic_regression(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="LogisticRegression_word2vec"
    )

    Results, validation_Results = modelling.logistic_regression(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="LogisticRegression_bert"
    )

    Results, validation_Results = modelling.multinomial_naive_bayes(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="MultinomialNB_tfidf1gram"
    )

    Results, validation_Results = modelling.support_vector_machine(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="SVM_tfidf1gram"
    )

    Results, validation_Results = modelling.support_vector_machine(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="SVM_word2vec"
    )

    Results, validation_Results = modelling.support_vector_machine(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="SVM_bert"
    )

    Results, validation_Results = modelling.random_forest_classifier(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="RandomForest_tfidf1gram"
    )

    Results, validation_Results = modelling.random_forest_classifier(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="RandomForest_word2vec"
    )

    Results, validation_Results = modelling.random_forest_classifier(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="RandomForest_bert"
    )

    Results, validation_Results = modelling.xgboost_classifier(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="XGBoost_tfidf1gram"
    )

    Results, validation_Results = modelling.xgboost_classifier(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="XGBoost_word2vec"
    )

    Results, validation_Results = modelling.xgboost_classifier(
        X_train, y_train, X_test, y_test, Results, validation_Results, model_name="XGBoost_bert"
    )

    output = ClassificationOutput()  # class in [output.py](output.py)
    output_result_file = os.path.join(output_folder, "classification_results.csv")
    summary, model_pkl_file_name, embedding_name = output.generate_classification_excel_output(
        Results, validation_Results, output_result_file
    )

    # determine embedding pkl filename from embedding_name
    if "tfidf" in embedding_name.lower():
        embedding_pkl_file_name = "tfidf_vectorizer_ngram1.pkl"
    elif "word2vec" in embedding_name.lower():
        embedding_pkl_file_name = "word2vec.pkl"
    elif "bert" in embedding_name.lower():
        embedding_pkl_file_name = "bert.pkl"
    else:
        embedding_pkl_file_name = ""

    sample_prediction_file_name = "sample_prediction.csv"
    # Fixed parameter order to match output.generate_test_prediction_excel signature
    output.generate_test_prediction_excel(
        X_test,
        embedding_name,
        model_pkl_file_name,
        embedding_pkl_file_name,
        label_pkl_file_name,
        embeddings,
        fields,
        label,
        output_folder,
        sample_prediction_file_name,
    )

    logging.info(f"Classification process completed in {time.time() - start_time} seconds.")

    # copy collaterals: utils.copy_deployment_collaterals(source_dir, target_dir, model)
    try:
        copy_deployment_collaterals(os.getcwd(), output_folder, "NLP Classification")
    except Exception as e:
        logging.warning(f"copy_deployment_collaterals failed: {e}")

    preprocess_script = "preprocess.py"
    output_preprcess_script = os.path.join(output_folder, preprocess_script)
    try:
        shutil.copyfile(preprocess_script, output_preprcess_script)
    except Exception as e:
        logging.warning(f"Failed to copy preprocess script: {e}")

    config = configparser.ConfigParser()
    config['DEFAULT'] = {}
    config['DEFAULT']['fields'] = ','.join(fields)
    config['DEFAULT']['label'] = label
    config['DEFAULT']['output_folder'] = output_folder
    config['DEFAULT']['model_pkl_file_name'] = model_pkl_file_name
    config['DEFAULT']['embedding_pkl_file_name'] = embedding_pkl_file_name
    config['DEFAULT']['sample_prediction_file_name'] = sample_prediction_file_name
    config['DEFAULT']['embedding_name'] = embedding_name

    config_file = "ssmp.conf"
    output_config_file = os.path.join(output_folder, config_file)
    with open(output_config_file, 'w') as configfile:
        config.write(configfile)

    customer_files = [
        'deployment_script.py',
        'requirements.txt',
        model_pkl_file_name,
        embedding_pkl_file_name,
        sample_prediction_file_name,
        preprocess_script,
        config_file,
        label_pkl_file_name,
    ]

    end_time = time.time()
    logging.info(f"Classification process completed in {end_time - start_time} seconds.")

    return summary, customer_files, len(Results), processing_logger

if __name__ == "__main__":
    setup_logging()
    logging.info("Starting classification process...")

    file = "input_data.csv"  # Replace with your input file
    fields = ["text_field"]  # Replace with your text fields
    label = "label_field"  # Replace with your label field
    output_folder = "output"  # Replace with your desired output folder

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    try:
        summary, customer_files, num_models, processing_logger = classification_process(file, fields, label, output_folder)
        logging.info("Classification process completed successfully.")
    except Exception as e:
        logging.error(f"An error occurred during the classification process: {e}")
        logging.error(traceback.format_exc())


