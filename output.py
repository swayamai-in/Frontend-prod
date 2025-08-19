import os
import re
import pandas as pd
import joblib
from openpyxl import load_workbook
import logging
from sklearn.metrics import confusion_matrix, classification_report

logging.getLogger(__name__)

def _sanitize_sheet_name(name: str) -> str:
    n = re.sub(r'[^A-Za-z0-9 _-]', '_', name)[:31]
    return n or "Sheet"

class BaseExcelMixin:
    def _load_data_from_excel(self, file_path, sheet_name=None):
        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)
        return pd.read_excel(file_path, sheet_name=sheet_name)

    def _write_data_to_excel(self, df: pd.DataFrame, file_path: str, sheet_name: str, mode: str = "w"):
        # mode 'w' will overwrite; mode 'a' will append sheet
        sheet = _sanitize_sheet_name(sheet_name)
        if mode == "w" or not os.path.exists(file_path):
            with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name=sheet, index=False)
        else:
            # append/replace sheet using pandas-native append mode
            try:
                with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                    df.to_excel(writer, sheet_name=sheet, index=False)
            except TypeError:
                # older pandas without if_sheet_exists
                with pd.ExcelWriter(file_path, engine='openpyxl', mode='a') as writer:
                    df.to_excel(writer, sheet_name=sheet, index=False)

class DuplicateCodeDetectionOutput(BaseExcelMixin):
    def generate_excel_output(self, results_df: pd.DataFrame, results_file_path: str):
        self._write_data_to_excel(results_df, results_file_path, sheet_name='duplicates', mode='w')

    def get_summary(self, results_df: pd.DataFrame) -> pd.DataFrame:
        return results_df.describe()

class ClusterOutput(BaseExcelMixin):
    def __init__(self):
        pass

    def generate_clustering_output(self, data: pd.DataFrame, results: pd.DataFrame, output_result_file: str, fields: list):
        # Write results and the per-row cluster assignments for top 3 models
        with pd.ExcelWriter(output_result_file, engine='openpyxl') as writer:
            # 1) summary of models (existing behavior)
            try:
                results.to_excel(writer, sheet_name='clusters', index=False)
            except Exception:
                # fall back to best-effort
                pd.DataFrame(results).to_excel(writer, sheet_name='clusters', index=False)

            # 2) top-3 per-row clusters (new)
            try:
                if results is not None and hasattr(results, 'empty') and not results.empty and 'Model Name' in results.columns:
                    model_names = [str(m) for m in results['Model Name'].tolist()]
                    # Keep only cluster columns that actually exist in data
                    model_cols = [m for m in model_names if m in data.columns]

                    if model_cols:
                        base_cols = [c for c in list(fields) + (['Cleaned_data'] if 'Cleaned_data' in data.columns else []) if c in data.columns]
                        top3_df = data[base_cols + model_cols].copy()
                        top3_df.to_excel(writer, sheet_name=_sanitize_sheet_name('top3_clusters'), index=False)
            except Exception as e:
                logging.error(f"Failed to write top3_clusters sheet: {e}")

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        return Results.describe()

    def get_model_and_feature_importance(self, best_model_name: str, data, features: list, output_folder: str):
        return None

    def permutation_importance(self, X, model, num_permutations: int = 10):
        return {}

class ClassificationOutput(BaseExcelMixin):
    def __init__(self):
        pass

    def generate_classification_excel_output(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str, eval_details=None, class_names=None):
        # write results + validation
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            Results.to_excel(writer, sheet_name='results', index=False)
            validation_Results.to_excel(writer, sheet_name='validation', index=False)

            # extra: per-model confusion matrix and per-class metrics
            if eval_details:
                # bound class_names if provided
                labels = list(range(len(class_names))) if class_names is not None else None
                target_names = list(class_names) if class_names is not None else None
                for i, ed in enumerate(eval_details):
                    model_name = ed.get('model_name', f'model_{i}')
                    y_true = ed['y_true']
                    y_pred = ed['y_pred']

                    # confusion matrix
                    cm = confusion_matrix(y_true, y_pred, labels=labels)
                    if target_names is None:
                        # derive sorted unique labels as strings
                        uniq = sorted(set(y_true) | set(y_pred))
                        tn = [str(u) for u in uniq]
                        cm_df = pd.DataFrame(cm, index=tn, columns=tn)
                    else:
                        cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
                    cm_sheet = _sanitize_sheet_name(f'cm_{model_name[:20]}')
                    cm_df.to_excel(writer, sheet_name=cm_sheet)

                    # per-class metrics
                    report = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
                    report_df = pd.DataFrame(report).transpose()
                    rp_sheet = _sanitize_sheet_name(f'report_{model_name[:20]}')
                    report_df.to_excel(writer, sheet_name=rp_sheet)

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        return Results.describe()

    def generate_test_prediction_excel(self, Data: pd.DataFrame, embedding_name: str, model_pkl_file_name: str,
                                       embedding_pkl_file_name: str, label_pkl_file_name: str,
                                       embeddings_module, fields: list, label: str,
                                       output_folder: str, sample_prediction_file_name: str):
        # load model, embeddings and label encoder then predict and save
        model_path = os.path.join(output_folder or '.', model_pkl_file_name)
        label_path = os.path.join(output_folder or '.', label_pkl_file_name)
        model = joblib.load(model_path)
        label_encoder = joblib.load(label_path)

        # produce features
        if embedding_name.startswith('tfidf_svd'):
            X_sparse = embeddings_module.embeddings_tfidf_test_data(Data['Cleaned_data'], sparse_return=True)
            X_feat = embeddings_module.svd_transform(X_sparse)
        elif embedding_name.startswith('tfidf'):
            X_feat = embeddings_module.embeddings_tfidf_test_data(Data['Cleaned_data'], sparse_return=False)
        elif embedding_name.startswith('w2v'):
            X_feat = embeddings_module.embeddings_word2vec_test_data(Data['Cleaned_data'])
        elif embedding_name.startswith('bert'):
            X_feat = embeddings_module.embeddings_bert(Data['Cleaned_data'])
        else:
            X_feat = embeddings_module.embeddings_tfidf_test_data(Data['Cleaned_data'], sparse_return=False)

        preds = model.predict(X_feat)
        decoded = label_encoder.inverse_transform(preds)
        out_df = Data.copy()
        out_df['predicted_label_encoded'] = preds
        out_df['predicted_label'] = decoded
        output_file = os.path.join(output_folder or '.', sample_prediction_file_name)
        out_df.to_csv(output_file, index=False)
        return output_file

class NonNlpClassificationOutput(ClassificationOutput):
    def generate_classification_excel_output(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        super().generate_classification_excel_output(Results, validation_Results, file_path)

    def generate_test_prediction_excel(self, Data: pd.DataFrame, model_pkl_file_name: str,
                                       numerical_cols_scaled: dict, fields: list, label: str,
                                       output_folder: str, label_pkl_file_name: str, sample_prediction_file_name: str):
        model_path = os.path.join(output_folder or '.', model_pkl_file_name)
        label_path = os.path.join(output_folder or '.', label_pkl_file_name)
        model = joblib.load(model_path)
        label_encoder = joblib.load(label_path)
        # assume Data already preprocessed numeric
        preds = model.predict(Data[fields].values)
        decoded = label_encoder.inverse_transform(preds)
        out_df = Data.copy()
        out_df['predicted_label_encoded'] = preds
        out_df['predicted_label'] = decoded
        output_file = os.path.join(output_folder or '.', sample_prediction_file_name)
        out_df.to_csv(output_file, index=False)
        return output_file

# Other classes kept minimal / unchanged (stubs)
class NonNLPRegressionOutput(BaseExcelMixin):
    pass

class NLPRegressionOutput(BaseExcelMixin):
    pass

class DLClassificationOutput(BaseExcelMixin):
    def load_model(self, output_folder: str, model_file_name: str):
        return joblib.load(os.path.join(output_folder, model_file_name))

    def pad_sequences(self, batch):
        return batch

    def generate_excel_output_summary(self, Results: pd.DataFrame, validation_Results: pd.DataFrame, file_path: str):
        # Minimal writer for DL flows: just write results and validation sheets
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            try:
                Results.to_excel(writer, sheet_name='results', index=False)
            except Exception:
                pd.DataFrame(Results).to_excel(writer, sheet_name='results', index=False)
            try:
                validation_Results.to_excel(writer, sheet_name='validation', index=False)
            except Exception:
                pd.DataFrame(validation_Results).to_excel(writer, sheet_name='validation', index=False)

    def get_summary(self, Results: pd.DataFrame) -> pd.DataFrame:
        return Results.describe()

    def predict_and_save_to_excel(self, validation_loader, best_model_file_name: str, output_folder: str,
                                  fields: list, valid_df: pd.DataFrame, label_pkl_file_name: str, label: str):
        model = self.load_model(output_folder, best_model_file_name)
        # placeholder: produce CSV with no predictions
        out_file = os.path.join(output_folder or '.', 'dl_predictions.csv')
        valid_df.to_csv(out_file, index=False)
        return out_file