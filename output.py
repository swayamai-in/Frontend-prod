import os
import re
import pandas as pd
import numpy as np
import joblib
import dill
from openpyxl import load_workbook
import torch
import torch.nn as nn

from sklearn.cluster import KMeans, DBSCAN, AffinityPropagation, AgglomerativeClustering
from sklearn.metrics import silhouette_score

class ClusterOutput:
    def __init__(self):
        pass

    def _load_data_from_excel(self, file_path, sheet_name):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return df
    
    def _write_data_to_excel(self, df, file_path, sheet_name):
        with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    def generate_clustering_output(self, Data. Results, output_result_file, fields):
        min_val = Results["calinski_harabasz_score"].min()
        max_val = Results["calinski_harabasz_score"].max()
        Results["calinski_harabasz_score_Normalized"] = (Results["calinski_harabasz_score"] - min_val) / (max_val - min_val)
        Results["Sort Index"] = (Results["silhouette_score"] + Results["calinski_harabasz_score_Normalized"] - Results["davies_bouldin_score"])
        Results["Model_Rank"] = Results["Sort Index"].rank(ascending=False, method='first')
        self._write_data_to_excel(data, outputfile, "Clusters")
        self._write_data_to_excel(Results, outputfile, "performance Metrics", mode="a")
        summary = self.get_summary(Results)
        self._write_data_to_excel(summary, output_result_file, "Performance Metrics")

        top_3_models = summary["Model Name"].tolist()
        data = self._load_data_from_excel(outputfile, "Clusters")

        cols_to_keep = [*fields] + top_3_models
        cols = data.columns

        for col in cols:
            if col not in cols_to_keep:
                data.drop(col, axis="columns", inplace=True)

        self._write_data_to_excel(data, output_result_file, "Clusters", mode="a")
        return summary
    
    def get_summary(self, Results):
        summary_sorted = Results.sort_values(by="Model_Rank", ascending=False)
        summary_filtered = summary_sorted.iloc[:3]
        return summary_filtered.drop("Sort Index", axis="columns")
    
    def get_model_and_feature_Importance(seld, best_model_name, data, features, output_folder):
        model_name = best_model_name.split("_")[0]
        number_macth = re.search(r'\d+$', best_model_name)
        num_clusters = int(number_macth.group()) if number_macth else None

        if model_name == "KMeans":
            kmeans_Kwargs = {
                "n_clusters": num_clusters,
                "init": "k-means++",
                "n_init": 10,
                "max_iter": 300,
                "random_state": 42
            }
            model = KMeans(**kmeans_Kwargs)
            importances = self.permutatuion_importance(data, model)
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)
        elif model_name == "agglomerativeClustering":
            model = AgglomerativeClustering(n_clusters=num_clusters)
            importances = self.permutatuion_importance(data, model)
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)
        elif model_name == "DBSCAN":   
            model = DBSCAN(eps=0.5, min_samples=5)
            importances = self.permutatuion_importance(data, model)
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)    
        elif model_name == "AffinityPropagation":
            model = AffinityPropagation()
            importances = self.permutatuion_importance(data, model)
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)

        model.fit(data)
        model_pkl_file = os.path.join(output_folder, f"{model_name}.pkl")
        joblib.dump(model, model_pkl_file)

        return f"{model_name}_model.pkl", feature_importance
    
    def permutatuion_importance(self, X, model, num_permutuations=10):
        baseline_score = silhouette_score(X, model.fit_predict(X))
        importances = np.zeros(X.shape[1])

        for i in range(X.shape[1]):
            for _ in range(num_permutuations):
                X_permuted = X.copy()
                np.random.shuffle(X_permuted[:, i].values)
                try:
                    score = silhouette_score(X_permuted, model.fit_predict(X_permuted))
                except ValueError:
                    score = 0
                importances[i] = baseline_score - np.mean(score)
        return importances
    
class ClassificationOutput:
    def __init__(self):
        pass

    def _load_data_from_excel(self, file_path, sheet_name):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return df
    
    def _write_data_to_excel(self, data, file_path, sheet_name):
        with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
            data.to_excel(writer, sheet_name=sheet_name, index=False)

    def generate_classification_excel_output(self, Results, validation_Results, file_path):
        validation_Results["Model_Rank = validation_Results["validaion_average_score"].rank(ascending=False, method='first')
        validation_results = validation_Results.sort_values(by="Model_Rank", ascending=False)
        best_model_name = validation_Results.iloc[0]["Model Name"]
        model_pkl_file_name = f"{best_model_name}_model.pkl"

        emdedding_name = best_model_name.split("_")[1]

        
        self._write_data_to_excel(validation_Results, file_path, "Validation Results")
        self._write_data_to_excel(Results, file_path, "Training Results", mode="a")
        
        summary = self.get_summary(Validation_Results)
        return summary, model_pkl_file_name, emdedding_name
    def get_summary(self, Results):
        Results.drop("Validation_average_score", axis="columns", inplace=True)
        Results.drop("Model_Rank", axis="columns", inplace=True)
        Results["validation_accuracy"] = Results["validation_accuracy"].apply(lambda x: f"{x:.2%}").format(x)
        Results["validation_f1_weighted"] = Results["validation_f1_weighted"].apply(lambda x: f"{x:.2%}").format(x)
        Results["validation_precision_weighted"] = Results["validation_precision_weighted"].apply(lambda x: f"{x:.2%}").format(x)
        Results["validation_recall_weighted"] = Results["validation_recall_weighted"].apply(lambda x: f"{x:.2%}").format(x)
        return Results.head(1)

    def generate_test_prediction_excel(self, Data, emdedding_name, model_pkl_file_name, emdedding_pkl_file_name, label_pkl_file_name,emdeddings,fields,label,output_folder, sample_prediction_file_name):
        Data.reset_index(drop=True, inplace=True)
        test_input_data = Data["Cleaned_data"].values
        if "tfidf" in emdedding_name:
            emdedder = joblib.load(os.path.join(output_folder, emdedding_pkl_file_name))
            test_input_data = emdeddedder.transform(test_input_data.astype("U"))
            test_input_data = test_input_data.toarray()

        if "w2v" in emdedding_name:
            emdedder = joblib.load(os.path.join(output_folder, emdedding_pkl_file_name))
            test_input_data = emdeddings.vectorize(test_input_data, model =emdedder)
            num_features = len(test_input_data[0])

        if "bert" in emdedding_name:
            test_input_data = embeddings.embeddings_bert(test_input_data)
            num_features = test_input_data.shape[1]
          
        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(test_input_data)

        Data["predicted_classes"] = label_encoder.inverse_transform(predictions)
        Data = Data[[*fields, label,"predicted_classes"]]
        Data.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)

class NonNlpClassificationOutput:
    def __init__(self):
        pass

    def _load_data_from_excel(self, file_path, sheet_name):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return df
    
    def _write_data_to_excel(self, data, file_path, sheet_name):
        with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
            data.to_excel(writer, sheet_name=sheet_name, index=False)   

    def generate_classification_excel_output(self, Results, validation_Results, file_path):
        validation_Results["Model_Rank"] = validation_Results["validation_average_score"].rank(ascending=False, method='first')
        validation_results = validation_Results.sort_values(by="Model_Rank", ascending=False)
        best_model_name = validation_Results.iloc[0]["Model Name"]
        model_pkl_file_name = f"{best_model_name}_model.pkl"


        self._write_data_to_excel(validation_Results, file_path, "Validation Results")
        self._write_data_to_excel(Results, file_path, "Training Results", mode="a")
        
        summary = self.get_summary(validation_Results)
        return summary, model_pkl_file_name

    def get_summary(self, Results):
        Results.drop("Validation_average_score", axis="columns", inplace=True)
        Results.drop("Model_Rank", axis="columns", inplace=True)
        Results["validation_accuracy"] = Results["validation_accuracy"].apply(lambda x: f"{x:.2%}").format(x)
        Results["validation_f1_weighted"] = Results["validation_f1_weighted"].apply(lambda x: f"{x:.2%}").format(x)
        Results["validation_precision_weighted"] = Results["validation_precision_weighted"].apply(lambda x: f"{x:.2%}").format(x)
        Results["validation_recall_weighted"] = Results["validation_recall_weighted"].apply(lambda x: f"{x:.2%}").format(x)
        return Results.head(1)

    def generate_test_prediction_excel(self, Data, model_pkl_file_name, numerical_cols_scaled, fields, label, output_folder, label_pkl_file_name,sample_prediction_file_name):
        Data.reset_index(drop=True, inplace=True)
        input_data = Data[list(numerical_cols_scaled.keys())]
        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(input_data) 

        Data["predicted_classes"] = label_encoder.inverse_transform(predictions)
        Data = Data[[*fields, label, "predicted_classes"]]
        Data.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)
    
    def generate_feature_importance(self, features, output_folder, model_pkl_file_name):
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        if "logisticRegression" in model_pkl_file_name:
            feature_importance = pd.Series(np.abs(model.coef_[0]), index=features).sort_values(ascending=False)
        
        elif "naiveBayes" in model_pkl_file_name:
            feature_log_probs = model.feature_log_prob_
            cumulative_feature_importance = np.sum(feature_log_probs, axis=0)
            feature_importance = pd.Series(cumulative_feature_importance, index=features).sort_values(ascending=False)
        
        elif "svm" in model_pkl_file_name:
            feature_importance = model.coef_
            mean_feature_importance = np.mean(np.abs(feature_importances), axis=0)
            feature_importance = pd.Series(mean_feature_importance, index=features).sort_values(ascending=False)

        elif "rfc" in model_pkl_file_name:
            importances = model.feature_importances_
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)
        
        elif "xgb" in model_pkl_file_name:
            importances = model.feature_importances_
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)

        return feature_importance


class NonNLPRegressionOutput:
    def __init__(self):
        pass

    def _load_data_from_excel(self, file_path, sheet_name):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return df
    
    def _write_data_to_excel(self, data, file_path, sheet_name):
        with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
            data.to_excel(writer, sheet_name=sheet_name, index=False)

    def generate_regression_excel_output(self, Results, validation_Results, file_path):
        validation_Results["Model_Rank"] = validation_Results["validation_average_score"].rank(ascending=False, method='first')
        validation_results = validation_Results.sort_values(by="Model_Rank", ascending=False)
        best_model_name = validation_Results.iloc[0]["Model Name"]
        model_pkl_file_name = f"{best_model_name}_model.pkl"

        self._write_data_to_excel(validation_Results, file_path, "Validation Results")
        self._write_data_to_excel(Results, file_path, "Training Results", mode="a")
        
        summary = self.get_summary(validation_Results)
        return summary, model_pkl_file_name

    def get_summary(self, Results):
        Results.drop("Model_Rank", axis="columns", inplace=True)
        Results["validation_mean_squared_error"] = Results["validation_mean_squared_error"].apply(lambda x: f"{x:.2f}").format(x)
        Results["validation_mean_absolute_error"] = Results["validation_mean_absolute_error"].apply(lambda x: f"{x:.2f}").format(x)
        Results["Validation_r2"] = Results["Validation_r2"].apply(lambda x: f"{x:.2%}").format(x)
        return Results.head(1)

    def generate_test_prediction_excel(self, Data, model_pkl_file_name, numerical_cols_scaled, fields, label, output_folder, label_pkl_file_name, sample_prediction_file_name):
        Data.reset_index(drop=True, inplace=True)
        input_data = Data[list(numerical_cols_scaled.keys())]
        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(input_data)

        Data["predictions"] = predictions
        Data = Data[[*fields, label, "predictions"]]
        Data.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)

    def generate_feature_importance(self, features, output_folder, model_pkl_file_name):
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        if "linearRegression" in model_pkl_file_name:
            feature_importance = pd.Series(np.abs(model.coef_), index=features).sort_values(ascending=False)
        
        elif "supportVectorRegressor" in model_pkl_file_name:
            feature_importance = pd.Series(np.abs(model.coef_), index=features).sort_values(ascending=False)
            mean_feature_importance = np.mean(np.abs(feature_importance), axis=0)
            feature_importance = pd.Series(mean_feature_importance, index=features).sort_values(ascending=False)
           
        
        elif "decisonTreeRegressor" in model_pkl_file_name:
            importances = model.feature_importances_
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)
            
        
        elif "rfRegressor" in model_pkl_file_name:
            importances = model.feature_importances_
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False
          
        elif "xgb_regressor" in model_pkl_file_name:
            importances = model.feature_importances_
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)

        elif "bayesian_ridge_regressor" in model_pkl_file_name:
            importances = model.feature_importances_
            feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)

        
        return feature_importance