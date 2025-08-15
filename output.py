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

class BaseExcelMixin:
    def _load_data_from_excel(self, file_path, sheet_name):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
        return pd.read_excel(file_path, sheet_name=sheet_name)

    def _write_data_to_excel(self, df: pd.DataFrame, file_path: str, sheet_name: str, mode: str = "w"):
        """
        Write DataFrame to Excel file. mode='w' (overwrite) or 'a' (append sheet).
        """
        # ensure DataFrame
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)

        if mode == "w" or not os.path.exists(file_path):
            with pd.ExcelWriter(file_path, engine="openpyxl", mode="w") as writer:
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            # append sheet
            book = load_workbook(file_path)
            with pd.ExcelWriter(file_path, engine="openpyxl", mode="a") as writer:
                writer.book = book
                # replace sheet if exists
                if sheet_name in book.sheetnames:
                    del book[sheet_name]
                    writer.book = book
                df.to_excel(writer, sheet_name=sheet_name, index=False)

    @staticmethod
    def _format_percentage_series(series: pd.Series) -> pd.Series:
        return series.map(lambda x: f"{x:.2%}" if pd.notnull(x) else x)

    @staticmethod
    def _format_float_series(series: pd.Series, precision: int = 2) -> pd.Series:
        fmt = f"{{:.{precision}f}}"
        return series.map(lambda x: fmt.format(x) if pd.notnull(x) else x)


class DuplicateCodeDetectionOutput(BaseExcelMixin):
    def generate_excel_output(self, results_df: pd.DataFrame, results_file_path: str):
        results_df = results_df.sort_values(by="CommonLineCount", ascending=False)
        self._write_data_to_excel(results_df, results_file_path, "Duplicate Code Detection Results", mode="w")

    def get_summary(self, results_df: pd.DataFrame) -> pd.DataFrame:
        cols = ["File1", "File2", "CommonLineCount", "LineSimilarity%"]
        available = [c for c in cols if c in results_df.columns]
        df_filtered = results_df[available].copy()
        summary_sorted = df_filtered.sort_values(by=available[2] if len(available) >= 3 else df_filtered.columns[0], ascending=False)
        summary_sorted = summary_sorted.reset_index(drop=True)
        summary_sorted.index = summary_sorted.index + 1
        return summary_sorted.iloc[:10]


class ClusterOutput(BaseExcelMixin):
    def __init__(self):
        pass

    def generate_clustering_output(self, data: pd.DataFrame, results: pd.DataFrame, output_result_file: str, fields: list):
        """
        data: DataFrame containing cluster assignments and features
        results: DataFrame with clustering metrics including calinski_harabasz_score, silhouette_score, davies_bouldin_score, Model Name
        output_result_file: path to excel file to write results
        fields: list of column names from `data` to keep in cluster sheet
        """
        Results = results.copy()

        # normalize calinski_harabasz_score safely
        if "calinski_harabasz_score" in Results.columns:
            min_val = Results["calinski_harabasz_score"].min()
            max_val = Results["calinski_harabasz_score"].max()
            if pd.isnull(min_val) or pd.isnull(max_val) or max_val == min_val:
                Results["calinski_harabasz_score_Normalized"] = 0.0
            else:
                Results["calinski_harabasz_score_Normalized"] = (Results["calinski_harabasz_score"] - min_val) / (max_val - min_val)
        else:
            Results["calinski_harabasz_score_Normalized"] = 0.0

        # compute sort index and rank
        sil = Results.get("silhouette_score", 0)
        dav = Results.get("davies_bouldin_score", 0)
        Results["Sort Index"] = sil + Results["calinski_harabasz_score_Normalized"] - dav
        Results["Model_Rank"] = Results["Sort Index"].rank(ascending=False, method="first")

        # write performance metrics (overwrite)
        self._write_data_to_excel(Results, output_result_file, "Performance Metrics", mode="w")

        # write clusters (append) - keep only requested fields + top models if present
        top_models = Results.sort_values(by="Model_Rank", ascending=False).head(3).get("Model Name", []).tolist()
        cols_to_keep = [c for c in list(fields) + top_models if c in data.columns]
        clusters_df = data[cols_to_keep].copy() if cols_to_keep else pd.DataFrame()
        if not clusters_df.empty:
            self._write_data_to_excel(clusters_df, output_result_file, "Clusters", mode="a")

        summary = self.get_summary(Results)
        # ensure summary written as well
        self._write_data_to_excel(summary, output_result_file, "Top Models", mode="a")
        return summary

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        summary_sorted = Results.sort_values(by="Model_Rank", ascending=False)
        summary_filtered = summary_sorted.iloc[:3].copy()
        if "Sort Index" in summary_filtered.columns:
            summary_filtered = summary_filtered.drop(columns=["Sort Index"])
        return summary_filtered

    def get_model_and_feature_importance(self, best_model_name: str, data, features: list, output_folder: str):
        """
        best_model_name expects forms like 'KMeans_5' or 'DBSCAN'
        data: DataFrame or ndarray with features only
        features: list of feature names (length must match data columns)
        """
        model_name = best_model_name.split("_")[0]
        number_match = re.search(r'\d+$', best_model_name)
        num_clusters = int(number_match.group()) if number_match else None

        mname = model_name.lower()
        if mname == "kmeans":
            model = KMeans(n_clusters=num_clusters or 8, init="k-means++", n_init=10, max_iter=300, random_state=42)
        elif mname in ("agglomerativeclustering", "agglomerative"):
            model = AgglomerativeClustering(n_clusters=num_clusters or 8)
        elif mname == "dbscan":
            model = DBSCAN(eps=0.5, min_samples=5)
        elif mname == "affinitypropagation":
            model = AffinityPropagation()
        else:
            raise ValueError(f"Unsupported clustering model: {model_name}")

        importances = self.permutation_importance(data, model)
        if features is None:
            features = [f"f{i}" for i in range(len(importances))]
        feature_importance = pd.Series(importances, index=features).sort_values(ascending=False)

        # fit and persist model
        try:
            model.fit(data)
        except Exception:
            # some clustering algorithms may not need fit separately (but most do)
            pass

        model_pkl_file = os.path.join(output_folder, f"{model_name}.pkl")
        joblib.dump(model, model_pkl_file)
        return os.path.basename(model_pkl_file), feature_importance

    def permutation_importance(self, X, model, num_permutations: int = 10):
        """
        Permutation importance for clustering using silhouette score difference.
        X: pandas DataFrame or numpy array
        Returns numpy array of importances length = n_features
        """
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = np.asarray(X)

        n_samples, n_features = X_arr.shape
        importances = np.zeros(n_features)

        # baseline
        try:
            labels = model.fit_predict(X_arr)
            baseline = silhouette_score(X_arr, labels)
        except Exception:
            baseline = 0.0

        for i in range(n_features):
            permuted_scores = []
            X_perm = X_arr.copy()
            for _ in range(num_permutations):
                col = X_perm[:, i].copy()
                np.random.shuffle(col)
                X_perm[:, i] = col
                try:
                    perm_labels = model.fit_predict(X_perm)
                    score = silhouette_score(X_perm, perm_labels)
                except Exception:
                    score = 0.0
                permuted_scores.append(score)
            importances[i] = baseline - np.mean(permuted_scores)
        return importances


class ClassificationOutput(BaseExcelMixin):
    def __init__(self):
        pass

    def generate_classification_excel_output(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        validation = validation_Results.copy()
        # compute rank
        if "validation_average_score" in validation.columns:
            validation["Model_Rank"] = validation["validation_average_score"].rank(ascending=False, method="first")
        else:
            validation["Model_Rank"] = 0
        validation_sorted = validation.sort_values(by="Model_Rank", ascending=False)
        best_model_name = validation_sorted.iloc[0]["Model Name"]
        model_pkl_file_name = f"{best_model_name}_model.pkl"
        embedding_name = best_model_name.split("_")[1] if len(best_model_name.split("_")) > 1 else ""

        self._write_data_to_excel(validation_sorted, file_path, "Validation Results", mode="w")
        self._write_data_to_excel(Results, file_path, "Training Results", mode="a")

        summary = self.get_summary(validation_sorted)
        return summary, model_pkl_file_name, embedding_name

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        df = Results.copy()
        for drop_col in ["Validation_average_score", "Model_Rank"]:
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])
        # format percentages
        for col in ["validation_accuracy", "validation_f1_weighted", "validation_precision_weighted", "validation_recall_weighted"]:
            if col in df.columns:
                df[col] = self._format_percentage_series(df[col])
        return df.head(1)

    def generate_test_prediction_excel(self, Data: pd.DataFrame, embedding_name: str, model_pkl_file_name: str,
                                       embedding_pkl_file_name: str, label_pkl_file_name: str,
                                       embeddings_module, fields: list, label: str,
                                       output_folder: str, sample_prediction_file_name: str):
        """
        embeddings_module: object providing vectorize / embeddings_bert methods if needed
        """
        df = Data.copy().reset_index(drop=True)
        test_input_data = df["Cleaned_data"].values

        if "tfidf" in embedding_name.lower():
            embeddedder = joblib.load(os.path.join(output_folder, embedding_pkl_file_name))
            test_input = embeddedder.transform(test_input_data.astype("U"))
            test_input = test_input.toarray()
        elif "w2v" in embedding_name.lower():
            embeddedder = joblib.load(os.path.join(output_folder, embedding_pkl_file_name))
            test_input = embeddings_module.vectorize(test_input_data, model=embeddedder)
            test_input = np.asarray(test_input)
        elif "bert" in embedding_name.lower():
            test_input = embeddings_module.embeddings_bert(test_input_data)
            test_input = np.asarray(test_input)
        else:
            # fallback: assume raw features provided elsewhere
            raise ValueError("Unsupported embedding type for test predictions")

        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(test_input)

        df["predicted_classes"] = label_encoder.inverse_transform(predictions)
        out_df = df[[*fields, label, "predicted_classes"]]
        out_df.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)
        return out_df


class NonNlpClassificationOutput(ClassificationOutput):
    def generate_classification_excel_output(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        # reuse parent implementation but ensure correct column names
        return super().generate_classification_excel_output(Results, validation_Results, file_path)

    def generate_test_prediction_excel(self, Data: pd.DataFrame, model_pkl_file_name: str,
                                       numerical_cols_scaled: dict, fields: list, label: str,
                                       output_folder: str, label_pkl_file_name: str, sample_prediction_file_name: str):
        df = Data.copy().reset_index(drop=True)
        input_data = df[list(numerical_cols_scaled.keys())].values
        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(input_data)

        df["predicted_classes"] = label_encoder.inverse_transform(predictions)
        out_df = df[[*fields, label, "predicted_classes"]]
        out_df.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)
        return out_df

    def generate_feature_importance(self, features: list, output_folder: str, model_pkl_file_name: str) -> pd.Series:
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))

        # logistic regression
        if "logisticregression" in model_pkl_file_name.lower() and hasattr(model, "coef_"):
            vals = np.abs(model.coef_).ravel()
            return pd.Series(vals, index=features).sort_values(ascending=False)

        # naive bayes
        if "naivebayes" in model_pkl_file_name.lower() and hasattr(model, "feature_log_prob_"):
            flp = model.feature_log_prob_
            vals = np.sum(flp, axis=0)
            return pd.Series(vals, index=features).sort_values(ascending=False)

        # svm
        if "svm" in model_pkl_file_name.lower() and hasattr(model, "coef_"):
            coef = model.coef_
            mean_vals = np.mean(np.abs(coef), axis=0)
            return pd.Series(mean_vals, index=features).sort_values(ascending=False)

        # tree-based
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
            return pd.Series(vals, index=features).sort_values(ascending=False)

        raise ValueError("Unsupported model for feature importance or model missing expected attributes.")


class NonNLPRegressionOutput(BaseExcelMixin):
    def generate_regression_excel_output(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        validation = validation_Results.copy()
        if "validation_average_score" in validation.columns:
            validation["Model_Rank"] = validation["validation_average_score"].rank(ascending=False, method="first")
        else:
            validation["Model_Rank"] = 0
        validation_sorted = validation.sort_values(by="Model_Rank", ascending=False)
        best_model_name = validation_sorted.iloc[0]["Model Name"]
        model_pkl_file_name = f"{best_model_name}_model.pkl"

        self._write_data_to_excel(validation_sorted, file_path, "Validation Results", mode="w")
        self._write_data_to_excel(Results, file_path, "Training Results", mode="a")

        summary = self.get_summary(validation_sorted)
        return summary, model_pkl_file_name

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        df = Results.copy()
        if "Model_Rank" in df.columns:
            df = df.drop(columns=["Model_Rank"])
        if "validation_mean_squared_error" in df.columns:
            df["validation_mean_squared_error"] = self._format_float_series(df["validation_mean_squared_error"], precision=2)
        if "validation_mean_absolute_error" in df.columns:
            df["validation_mean_absolute_error"] = self._format_float_series(df["validation_mean_absolute_error"], precision=2)
        if "Validation_r2" in df.columns:
            df["Validation_r2"] = self._format_percentage_series(df["Validation_r2"])
        return df.head(1)

    def generate_test_prediction_excel(self, Data: pd.DataFrame, model_pkl_file_name: str,
                                       numerical_cols_scaled: dict, fields: list, label: str,
                                       output_folder: str, label_pkl_file_name: str, sample_prediction_file_name: str):
        df = Data.copy().reset_index(drop=True)
        input_data = df[list(numerical_cols_scaled.keys())].values
        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(input_data)

        df["predictions"] = predictions
        out_df = df[[*fields, label, "predictions"]]
        out_df.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)
        return out_df

    def generate_feature_importance(self, features: list, output_folder: str, model_pkl_file_name: str) -> pd.Series:
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        fname = model_pkl_file_name.lower()

        if "linearregression" in fname or "supportvectorregressor" in fname:
            if hasattr(model, "coef_"):
                vals = np.abs(model.coef_).ravel()
                return pd.Series(vals, index=features).sort_values(ascending=False)

        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
            return pd.Series(vals, index=features).sort_values(ascending=False)

        # BayesianRidge or others may not have feature_importances_; try coef_
        if hasattr(model, "coef_"):
            vals = np.abs(model.coef_).ravel()
            return pd.Series(vals, index=features).sort_values(ascending=False)

        raise ValueError("Unsupported regression model for feature importance.")


class NLPRegressionOutput(BaseExcelMixin):
    def generate_regression_excel_output(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        validation = validation_Results.copy()
        if "validation_r2" in validation.columns:
            validation["Model_Rank"] = validation["validation_r2"].rank(ascending=False, method="first")
        else:
            validation["Model_Rank"] = 0
        validation_sorted = validation.sort_values(by="Model_Rank", ascending=False)
        best_model_name = validation_sorted.iloc[0]["Model Name"]
        model_pkl_file_name = f"{best_model_name}_model.pkl"
        embedding_name = best_model_name.split("_")[1] if len(best_model_name.split("_")) > 1 else ""

        self._write_data_to_excel(validation_sorted, file_path, "Validation Results", mode="w")
        self._write_data_to_excel(Results, file_path, "Training Results", mode="a")

        summary = self.get_summary(validation_sorted)
        return summary, model_pkl_file_name, embedding_name

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        df = Results.copy()
        if "Model_Rank" in df.columns:
            df = df.drop(columns=["Model_Rank"])
        if "validation_mean_squared_error" in df.columns:
            df["validation_mean_squared_error"] = self._format_float_series(df["validation_mean_squared_error"], precision=2)
        if "validation_mean_absolute_error" in df.columns:
            df["validation_mean_absolute_error"] = self._format_float_series(df["validation_mean_absolute_error"], precision=2)
        if "Validation_r2" in df.columns:
            df["Validation_r2"] = self._format_percentage_series(df["Validation_r2"])
        return df.head(1)

    def generate_test_prediction_excel(self, Data: pd.DataFrame, embedding_name: str, model_pkl_file_name: str,
                                       embedding_pkl_file_name: str, label_pkl_file_name: str,
                                       embeddings_module, numerical_cols_scaled: dict,
                                       features: list, textual_cols: list, target: str,
                                       output_folder: str, sample_prediction_file_name: str):
        df = Data.copy().reset_index(drop=True)
        test_input_text = df["Cleaned_data"].values

        if "tfidf" in embedding_name.lower():
            embeddedder = joblib.load(os.path.join(output_folder, embedding_pkl_file_name))
            text_emb = embeddedder.transform(test_input_text.astype("U")).toarray()
        elif "w2v" in embedding_name.lower():
            embeddedder = joblib.load(os.path.join(output_folder, embedding_pkl_file_name))
            text_emb = embeddings_module.vectorize(test_input_text, model=embeddedder)
            text_emb = np.asarray(text_emb)
        elif "bert" in embedding_name.lower():
            text_emb = embeddings_module.embeddings_bert(test_input_text)
            text_emb = np.asarray(text_emb)
        else:
            raise ValueError("Unsupported embedding type")

        numeric = df[list(numerical_cols_scaled.keys())].values if numerical_cols_scaled else np.zeros((len(df), 0))
        # concatenate along columns
        test_input = np.concatenate((text_emb, numeric), axis=1)

        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        model = joblib.load(os.path.join(output_folder, model_pkl_file_name))
        predictions = model.predict(test_input)

        df["predictions"] = predictions
        out_cols = [*features] if features else []
        out_cols += [*textual_cols] if textual_cols else []
        out_cols += [target, "predictions"]
        out_df = df[[c for c in out_cols if c in df.columns]]
        out_df.to_excel(os.path.join(output_folder, sample_prediction_file_name), index=False)
        return out_df


class DLClassificationOutput(BaseExcelMixin):
    def load_model(self, output_folder: str, model_file_name: str):
        with open(os.path.join(output_folder, model_file_name), "rb") as fh:
            return dill.load(fh)

    def pad_sequences(self, batch):
        # batch: list of tuples (tensor, label_tensor)
        texts = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        text_lengths = [t.size(0) for t in texts]
        texts_padded = nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=0)
        labels_stacked = torch.stack(labels, dim=0)
        return texts_padded, labels_stacked, text_lengths

    def generate_excel_output_summary(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        validation = validation_Results.copy()
        if "validation_model_average_score" in validation.columns:
            validation["Model_Rank"] = validation["validation_model_average_score"].rank(ascending=False, method="first")
        else:
            validation["Model_Rank"] = 0
        validation_sorted = validation.sort_values(by="Model_Rank", ascending=False)
        self._write_data_to_excel(validation_sorted, file_path, "Validation Results", mode="w")
        summary = self.get_summary(validation_sorted)
        return summary

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        df = Results.copy()
        for c in ["Model_Rank", "validation_model_average_score"]:
            if c in df.columns:
                df = df.drop(columns=[c])
        for col in ["validation_accuracy", "validation_f1_weighted", "validation_precision_weighted", "validation_recall_weighted"]:
            if col in df.columns:
                df[col] = self._format_percentage_series(df[col])
        return df.head(1)

    def predict_and_save_to_excel(self, validation_loader, best_model_file_name: str, output_folder: str,
                                  fields: list, valid_df: pd.DataFrame, label_pkl_file_name: str, label: str):
        best_model = self.load_model(output_folder, best_model_file_name)
        best_model.eval()
        all_fields = valid_df[fields].values.tolist()
        all_labels = valid_df[label].values.tolist()
        all_predictions = []

        with torch.no_grad():
            for batch in validation_loader:
                texts, labels, text_lengths = self.pad_sequences(batch)
                predicted_logits = best_model(texts, text_lengths)
                _, predicted = torch.max(predicted_logits, 1)
                all_predictions.extend(predicted.cpu().numpy().tolist())

        label_encoder = joblib.load(os.path.join(output_folder, label_pkl_file_name))
        decoded_predictions = label_encoder.inverse_transform(all_predictions)

        results_df = pd.DataFrame(all_fields, columns=fields)
        results_df[label] = all_labels
        results_df["prediction"] = decoded_predictions

        excel_file_name = os.path.join(output_folder, "validation_predictions.xlsx")
        results_df.to_excel(excel_file_name, index=False)
        return results_df