import os
import shutil
import pandas as pd
import time
import configparser
import logging
import traceback
import numpy as np

from sklearn.model_selection import train_test_split

from log_util import setup_logger, remove_logger
from utils import copy_deployment_collaterals
from preprocess import TextPreprocess, FeaturePreprocess
from embeddings import TextEmbeddings
from modelling import Regression
from output import NLPRegressionOutput, NonNLPRegressionOutput

def regression_process(file, fields, target, output_folder):
    start_time = time.time()
    summary = None
    customer_files =[]
    num_models =0
    feature_importance = None

    processing_logger = {
        "process_complete": False,
        "preprocessing_complete": False,
        "num_rows_dropped_in_preprocessing": 0,
        "row_with_missing_target_dropped": 0,
        "duplicate_input_rows_dropped": 0,
        "num_catg_cols_present": 0,
        "textual_cols":[],
        "features": [],
        "feature_importance": None
    }

    pd.set_option('display.max_columns', None)

    _, file_extension = os.path.splitext(file)
    if file_extension == ".csv":
        Data = pd.read_csv(file)
    elif file_extension == ".xlsx" or file_extension == ".xls":
        Data = pd.read_excel(file)
    else:
        raise ValueError("Unsupported file format")

    num_rows = Data.shape[0]

    Data = Data.dropna(subset=[target])
    processing_logger["row_with_missing_target_dropped"] = num_rows - Data.shape[0]

    Data = Data.drop_duplicates(subset=[*fields, target])

    num_rows = Data.shape[0]
    processing_logger["duplicate_input_rows_dropped"] = num_rows - Data.shape[0]

    Data.reset_index(drop=True, inplace=True)

    train_df, test_df = train_test_split(Data[*fields, target], test_size=0.2, random_state=42)

    Results = pd.DataFrame(columns=["Model Name", "best_params", "validation_mean_squared_error", "validation_mean_absolute_error","validation_r2_score"])

    modelling = Regression()
    modelling.set_output_folder(output_folder)

    feature_preprocess = FeaturePreprocess()
    preprocessed_train_data, textual_cols, datetime_cols, string_to_num_cols, categorical_cols_encoded, numerical_cols_scaled = feature_preprocess.preprocess_features(train_df[fields])

    target_aligned = train_df.loc[preprocessed_train_data.index, target]
    train_df_processed = pd.concat([preprocessed_train_data, target_aligned], axis=1)

    if numerical_cols_scaled:
        preprocessed_test_data = feature_preprocess.preprocess_test_data(test_df[fields], numerical_cols_scaled, datetime_cols, string_to_num_cols, textual_cols, textual_cols)
        target_aligned = test_df.loc[preprocessed_test_data.index, target]
        test_df_processed = pd.concat([preprocessed_test_data, target_aligned], axis=1)
    else:
        test_df_processed = test_df

    
    features = []
    if numerical_cols_scaled:
        processing_logger["num_catg_cols_present"] = True
        encoding_pkl_file_name = "encoding.pkl"
        imputer_pkl_file_name = "imputer.pkl"
        scaler_pkl_file_name = "scaler.pkl"
        encoding_pkl_file = os.path.join(output_folder, encoding_pkl_file_name)
        imputer_pkl_file = os.path.join(output_folder, imputer_pkl_file_name)
        scaler_pkl_file = os.path.join(output_folder, scaler_pkl_file_name)
        feature_preprocess.save_encodings(encoding_pkl_file, imputer_pkl_file, scaler_pkl_file)

        for feature in numerical_cols_scaled.keys():
            if numerical_cols_scaled[feature] in datetime_cols:
                features.append(datetime_cols[numerical_cols_scaled[feature]])
            elif numerical_cols_scaled[feature] in string_to_num_cols:
                features.append(string_to_num_cols[numerical_cols_scaled[feature]])
            elif numerical_cols_scaled[feature] in categorical_cols_encoded:
                features.append(categorical_cols_encoded[numerical_cols_scaled[feature]])
            else:
                features.append(numerical_cols_scaled[feature])
        
        processing_logger["features"] = features
    processing_logger["textual_cols"] = textual_cols
    if textual_cols:
        train_df_processed["concatenated_fields"] = train_df_processed[textual_cols].agg(" ".join, axis=1)  
        test_df_processed["concatenated_fields"] = test_df_processed[textual_cols].agg(" ".join, axis=1)

        num_rows = train_df_processed.shape[0]
        text_preprocess = TextPreprocess()
        selected_columns = [*(list(numerical_cols_scaled.keys())), target]

        train_df_processed = text_preprocess.preprocess_text(train_df_processed, selected_columns, "concatenated_fields")
        train_df_processed = train_df_processed.drop_duplicates(subset=["Cleaned_data", target])
        processing_logger["num_rows_dropped_in_text_preprocessing"] = num_rows - Data.shape[0]

        selected_columns =[*features, *textual_cols, *(list(numerical_cols_scaled.keys())), target]
        test_df_processed = text_preprocess.preprocess_text(test_df_processed, selected_columns, "concatenated_fields")
        test_df_processed = test_df_processed.drop_duplicates(subset=["Cleaned_data", target])
        processing_logger["preprocess_complete"] = True

        embeddings = TextEmbeddings()
        embeddings.set_output_folder(output_folder)

        tfidf_1gram_train = embeddings.embeddings_tfidf(train_df_processed["Cleaned_data"], ngram_range=(1, 1))
        tfidf_1gram_test = embeddings.embeddings_tfidf_test_data(test_df_processed["Cleaned_data"], ngram_range=(1, 1))

        tfidf_1gram_train = tfidf_1gram_train.toarray()
        tfidf_1gram_test = tfidf_1gram_test.toarray()

        w2v_train = embeddings.embeddings_word2vec(train_df_processed["Cleaned_data"])
        w2v_test = embeddings.embeddings_word2vec_test_data(test_df_processed["Cleaned_data"])

        w2v_train = w2v_train.toarray()
        w2v_test = w2v_test.toarray()

        bert_train = embeddings.embeddings_bert(train_df_processed["Cleaned_data"])
        bert_test = embeddings.embeddings_bert(test_df_processed["Cleaned_data"])
        
        if numerical_cols_scaled:
           tfidf_1gram_train = np.concatenate((tfidf_1gram_train, train_df_processed[list(numerical_cols_scaled.keys())].values), axis=1)
           tfidf_1gram_test = np.concatenate((tfidf_1gram_test, test_df_processed[list(numerical_cols_scaled.keys())].values), axis=1)

           w2v_train = np.concatenate((w2v_train, train_df_processed[list(numerical_cols_scaled.keys())].values), axis=1)
           w2v_test = np.concatenate((w2v_test, test_df_processed[list(numerical_cols_scaled.keys())].values), axis=1)

           bert_train = np.concatenate((bert_train, train_df_processed[list(numerical_cols_scaled.keys())].values), axis=1)
           bert_test = np.concatenate((bert_test, test_df_processed[list(numerical_cols_scaled.keys())].values), axis=1)

        y_train = train_df_processed[target]
        y_test = test_df_processed[target]

        Results, Validation_Results = modelling.linear_regression(
            Results,
            Validation_Results,
            tfidf_1gram_train,
            y_train,
            tfidf_1gram_test,
            y_test,
            model_name="linear_regression_tfidf"
        )

        Results, Validation_Results = modelling.decision_tree_regressor(
            Results,
            Validation_Results,
            tfidf_1gram_train,
            y_train,
            tfidf_1gram_test,
            y_test,
            model_name="decision_tree_regressor_tfidf"
        )

        Results, Validation_Results = modelling.random_forest_regressor(
            Results,
            Validation_Results,
            tfidf_1gram_train,
            y_train,
            tfidf_1gram_test,
            y_test,
            model_name="random_forest_regressor_tfidf"
        )

        Results, Validation_Results = modelling.xgboost_regressor(
            Results,
            Validation_Results,
            tfidf_1gram_train,
            y_train,
            tfidf_1gram_test,
            y_test,
            model_name="xgboost_regressor_tfidf"
        )

        Results, Validation_Results = modelling.support_vector_regressor(
            Results,
            Validation_Results,
            tfidf_1gram_train,
            y_train,
            tfidf_1gram_test,
            y_test,
            model_name="support_vector_regressor_tfidf"
        )

        Results, Validation_Results = modelling.bayesian_ridge_regressor(
            Results,
            Validation_Results,
            tfidf_1gram_train,
            y_train,
            tfidf_1gram_test,
            y_test,
            model_name="bayesian_ridge_regressor_tfidf"
        )

        Results, Validation_Results = modelling.linear_regression(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="linear_regression_w2v"
        )

        Results, Validation_Results = modelling.decision_tree_regressor(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="decision_tree_regressor_w2v"
        )

        Results, Validation_Results = modelling.bayesian_ridge_regressor(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="bayesian_ridge_regressor_w2v"
        )

        Results, Validation_Results = modelling.random_forest_regressor(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="random_forest_regressor_w2v"
        )

        Results, Validation_Results = modelling.xgboost_regressor(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="xgboost_regressor_w2v"
        )

        Results, Validation_Results = modelling.support_vector_regressor(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="support_vector_regressor_w2v"
        )

        Results, Validation_Results = modelling.bayesian_ridge_regressor(
            Results,
            Validation_Results,
            w2v_train,
            y_train,
            w2v_test,
            y_test,
            model_name="bayesian_ridge_regressor_w2v"
        )

        Results, Validation_Results = modelling.linear_regression(
            Results,
            Validation_Results,
            bert_train,
            y_train,
            bert_test,
            y_test,
            model_name="linear_regression_bert"
        )

        Results, Validation_Results = modelling.decision_tree_regressor(
            Results,
            Validation_Results,
            bert_train,
            y_train,
            bert_test,
            y_test,
            model_name="decision_tree_regressor_bert"
        )

        Results, Validation_Results = modelling.bayesian_ridge_regressor(
            Results,
            Validation_Results,
            bert_train,
            y_train,
            bert_test,
            y_test,
            model_name="bayesian_ridge_regressor_bert"
        )

        Results, Validation_Results = modelling.random_forest_regressor(
            Results,
            Validation_Results,
            bert_train,
            y_train,
            bert_test,
            y_test,
            model_name="random_forest_regressor_bert"
        )

        Results, Validation_Results = modelling.xgboost_regressor(
            Results,
            Validation_Results,
            bert_train,
            y_train,
            bert_test,
            y_test,
            model_name="xgboost_regressor_bert"
        )

        Results, Validation_Results = modelling.support_vector_regressor(
            Results,
            Validation_Results,
            bert_train,
            y_train,
            bert_test,
            y_test,
            model_name="support_vector_regressor_bert"
        )

        output = NLPRegressionOutput()
        output_result_file =os.path.join(output_folder, "regression_results.csv")
        summary, model_pkl_file_name, embedding_name = output.generate_regression_excel_output(
            Results, Validation_Results, output_result_file
        )

        if "tfidf1gram" in embedding_name:
            embedding_pkl_file_name = "tfidf_vectorizer_ngram1.pkl"
        elif "w2v" in embedding_name:
            embedding_pkl_file_name = "word2vec_model.pkl"

        elif "bert" in embedding_name:
            embedding_pkl_file_name = "bert_model.pkl"


        sample_prediction_file_name = "sample_prediction.csv"
        output.generate_test_prediction_excel(
            test_df_processed,embedding_name,model_pkl_file_name,embedding_pkl_file_name,embeddings,numerical_cols_scaled,textual_cols,features,target,output_folder,sample_prediction_file_name,)
        
        
        elif numerical_cols_scaled:
            train_data = train_df_processed[list(numerical_cols_scaled.keys())]
            train_target = train_df_processed[target].values
        
            test_data = test_df_processed[list(numerical_cols_scaled.keys())]
            test_target = test_df_processed[target].values

            Results, Validation_Results = modelling.decision_tree_regressor(
                Results,
                Validation_Results,
                train_data,
                train_target,
                test_data,
                test_target,
                model_name="decision_tree_regressor_numerical"
            )
        
            Results, Validation_Results = modelling.random_forest_regressor(
                Results,
                Validation_Results,
                train_data,
                train_target,
                test_data,
                test_target,
                model_name="random_forest_regressor_numerical"
            )
        
            Results, Validation_Results = modelling.support_vector_regressor(
                Results,
                Validation_Results,
                train_data,
                train_target,
                test_data,
                test_target,
                model_name="support_vector_regressor_numerical"
            )

            Results, Validation_Results = modelling.xgboost_regressor(
                Results,
                Validation_Results,
                train_data,
                train_target,
                test_data,
                test_target,
                model_name="xgboost_regressor_numerical"
            )

            Results, Validation_Results = modelling.bayesian_ridge_regressor(
                Results,
                Validation_Results,
                train_data,
                train_target,
                test_data,
                test_target,
                model_name="bayesian_ridge_regressor_numerical"
            )
        
            num_models = Results.shape[0]
            output = NonNLPRegressionOutput()
            output_result_file = os.path.join(output_folder, "regression_results_numerical.csv")
            summary, model_pkl_file_name, embedding_name = output.generate_regression_excel_output(
                Results, Validation_Results, output_result_file
            )
            feature_importance = output.generate_feature_importance(features, output_folder, model_pkl_file_name)

            # Generate SHAP values
            shap_values = output.generate_shap_values(train_data, model_pkl_file_name, output_folder)

            sample_prediction_file_name = "sample_prediction_numerical.csv"
            output.generate_test_prediction_excel(
                test_df_processed,  model_pkl_file_name, numerical_cols_scaled, features, target, output_folder, sample_prediction_file_name
            )
            

            if textual_cols and numerical_cols_scaled:
                copy_deployment_collaterals(model="Mixed Regression", output_folder=output_folder)
                preprocess_script = "preprocess.py"
                output_preprocess_script = os.path.join(output_folder, preprocess_script)
                shutil.copy(preprocess_script, output_preprocess_script)
                config = configparser.ConfigParser()

                config["DEFAULT"] = {}
                config["DEFAULT"]["embedding_name"] = embedding_name
                config["DEFAULT"]["model_pkl_file_name"] = model_pkl_file_name
                config["DEFAULT"]["embedding_pkl_file_name"] = embedding_pkl_file_name
                config["DEFAULT"]["cols"] = ", ".join(fields)
                config["DEFAULT"]["encoding_pkl_file_name"] = encoding_pkl_file_name
                config["DEFAULT"]['imputer_pkl_file_name'] = imputer_pkl_file_name
                config["DEFAULT"]["scaler_pkl_file_name"] = scaler_pkl_file_name
                config["DEFAULT"]["features"] = ", ".join(features)
                config["DEFAULT"]["datetime_cols"] = ", ".join(list(datetime_cols.values()))
                config["DEFAULT"]["string_to_num_cols"] = ", ".join(list(string_to_num_cols.values()))
                config["DEFAULT"]["numerical_cols"] = ", ".join(list(numerical_cols_scaled.values()))
                config["DEFAULT"]["Regression_type"] = "Mixed Regression"

                config_file = "ssmp.conf"
                output_config_file = os.path.join(output_folder, config_file)
                with open(output_config_file, "w") as config_file:
                    config.write(config_file)

                customer_files = [
                    'deployment.py',
                    requirements.txt',
                    model_pkl_file_name,
                    embedding_pkl_file_name,
                    preprocess_script,
                    encoding_pkl_file,
                    imputer_pkl_file,
                    scaler_pkl_file,
                    sample_prediction_file_name,
                    config_file,
                ]
            elif textual_cols:
                copy_deployment_collaterals(model="NLP Regression", output_folder=output_folder)
                preprocess_script = "preprocess.py"
                output_preprocess_script = os.path.join(output_folder, preprocess_script)
                shutil.copy(preprocess_script, output_preprocess_script)

                config = configparser.ConfigParser()
                config["DEFAULT"] = {}
                config["DEFAULT"]["embedding_name"] = embedding_name
                config["DEFAULT"]["model_pkl_file_name"] = model_pkl_file_name
                config["DEFAULT"]["embedding_pkl_file_name"] = embedding_pkl_file_name
                config["DEFAULT"]["cols"] = ", ".join(fields)
                config["DEFAULT"]["Regression_type"] = "NLP"

                config_file = "ssmp.conf"
                output_config_file = os.path.join(output_folder, config_file)
                with open(output_config_file, "w") as config_file:
                    config.write(config_file)

                customer_files = [
                    'deployment.py',
                    'requirements.txt',
                    model_pkl_file_name,
                    embedding_pkl_file_name,
                    preprocess_script,
                   
                    sample_prediction_file_name,
                    config_file,
                ]
            elif numerical_cols_scaled:

                copy_deployment_collaterals(model="NON NLP Regression", output_folder=output_folder)
                config = configparser.ConfigParser()
                config["DEFAULT"] = {}
              
                config["DEFAULT"]["model_pkl_file_name"] = model_pkl_file_name
                config["DEFAULT"]["encoding_pkl_file_name"] = encoding_pkl_file_name
                config["DEFAULT"]["imputer_pkl_file_name"] = imputer_pkl_file_name
                config["DEFAULT"]["scaler_pkl_file_name"] = scaler_pkl_file_name
                config["DEFAULT"]["features"] = ", ".join(features)
                config["DEFAULT"]["datetime_cols"] = ", ".join(list(datetime_cols.values()))
                config["DEFAULT"]["string_to_num_cols"] = ", ".join(list(string_to_num_cols.values()))
                config["DEFAULT"]["numerical_cols"] = ", ".join(list(numerical_cols_scaled.values()))
                config["DEFAULT"]["Regression_type"] = "NON NLP"

                config_file = "ssmp.conf"
                output_config_file = os.path.join(output_folder, config_file)
                with open(output_config_file, "w") as config_file:
                    config.write(config_file)

                customer_files = [
                    'deployment.py',
                    'requirements.txt',
                    model_pkl_file_name,
                    encoding_pkl_file_name,
                    imputer_pkl_file_name,
                    scaler_pkl_file_name,
                    sample_prediction_file_name,
                    config_file,
                ]
            
            processing_logger["process_complete"] = True
            processing_logger["feature_importance"] = feature_importance
        
            end_time = time.time()
            logging.info(f"Regression process completed in {end_time - start_time} seconds.")
        
            return summary, customer_files, len(Results), processing_logger
    
