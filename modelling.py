# Core libraries
import os
import logging
import numpy as np
import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import pandas as pd

logging.getLogger(__name__)

class ClusterModel:
    def __init__(self) -> None:
        pass

    def check_skewness(self, labels):
        return pd.Series(labels).value_counts(normalize=True).to_dict()

    # minimal stubs for clustering methods
    def KMeans(self, *args, **kwargs):
        raise NotImplementedError

    def agglomerative_clustering(self, *args, **kwargs):
        raise NotImplementedError

    def dbscan(self, *args, **kwargs):
        raise NotImplementedError

    def affinity_propagation(self, *args, **kwargs):
        raise NotImplementedError

class Classification:
    output_folder = None

    def __init__(self) -> None:
        # track how many hyperparameter combinations were evaluated across all models
        self.total_param_combinations = 0
        pass

    def set_output_folder(self, Output_folder):
        self.output_folder = Output_folder
        if self.output_folder and not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder, exist_ok=True)

    def _evaluate_model_with_grid_search(self, model, param_grid, X, y, X_test, y_test, Results: pd.DataFrame, validation_Results: pd.DataFrame, model_name: str):
        # Use 5-fold stratified CV and multi-metric scoring
        if len(np.unique(y)) < 2:
            # degenerate case: fit once, no CV
            model.fit(X, y)
            best = model
            best_params = getattr(model, 'get_params', lambda: {})()
            preds = best.predict(X_test)
            acc = accuracy_score(y_test, preds)
            prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
            Results.loc[len(Results)] = [model_name, str(best_params), np.nan, np.nan, np.nan, np.nan]
            validation_Results.loc[len(validation_Results)] = [model_name, str(best_params), acc, f1_w, prec_w, rec_w, f1_w]
            combos = 1
        else:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scoring = {
                'accuracy': 'accuracy',
                'f1_weighted': 'f1_weighted',
                'precision_weighted': 'precision_weighted',
                'recall_weighted': 'recall_weighted'
            }
            gs = GridSearchCV(
                model,
                param_grid,
                cv=cv,
                scoring=scoring,
                refit='f1_weighted',
                n_jobs=-1,
                verbose=0,
                error_score='raise'
            )
            gs.fit(X, y)
            best = gs.best_estimator_
            best_params = gs.best_params_
            cvres = gs.cv_results_
            combos = len(cvres['params'])
            bi = gs.best_index_
            mean_acc = cvres['mean_test_accuracy'][bi]
            mean_f1w = cvres['mean_test_f1_weighted'][bi]
            mean_precw = cvres['mean_test_precision_weighted'][bi]
            mean_recw = cvres['mean_test_recall_weighted'][bi]
            Results.loc[len(Results)] = [model_name, str(best_params), mean_acc, mean_f1w, mean_precw, mean_recw]

            preds = best.predict(X_test)
            acc = accuracy_score(y_test, preds)
            prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
            validation_Results.loc[len(validation_Results)] = [model_name, str(best_params), acc, f1_w, prec_w, rec_w, (mean_f1w + f1_w) / 2.0]

        # persist model
        model_file = os.path.join(self.output_folder or '.', f"{model_name.replace(' ','_')}_model.pkl")
        joblib.dump(best, model_file)

        # accumulate total combos evaluated
        try:
            self.total_param_combinations += int(combos)
        except Exception:
            pass
        return Results, validation_Results

    def logistic_regression(self, X, y, X_test, y_test, Results, validation_Results, model_name="LogisticRegression"):
        model = LogisticRegression(max_iter=2000, class_weight='balanced', n_jobs=-1 if hasattr(LogisticRegression(), 'n_jobs') else None)
        param_grid = {
            'C': [0.01, 0.1, 1.0, 10.0],
            'solver': ['liblinear', 'lbfgs'],
            'penalty': ['l2']
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)

    def multinomial_naive_bayes(self, X, y, X_test, y_test, Results, validation_Results, model_name="MultinomialNB"):
        from sklearn.naive_bayes import MultinomialNB
        model = MultinomialNB()
        param_grid = {'alpha': [0.1, 0.5, 1.0]}
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)

    def support_vector_machine(self, X, y, X_test, y_test, Results, validation_Results, model_name="SVM"):
        model = SVC(probability=True, class_weight='balanced')
        param_grid = {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)

    def random_forest_classifier(self, X, y, X_test, y_test, Results, validation_Results, model_name="RandomForest"):
        model = RandomForestClassifier(n_jobs=-1, class_weight='balanced')
        param_grid = {
            'n_estimators': [100, 300],
            'max_depth': [None, 10, 30],
            'max_features': ['sqrt', 'log2', 0.5]
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)

    def xgboost_classifier(self, X, y, X_test, y_test, Results, validation_Results, model_name="XGBoost"):
        model = XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            tree_method='hist',
            verbosity=0
        )
        param_grid = {
            'n_estimators': [200, 500],
            'max_depth': [4, 8],
            'learning_rate': [0.05, 0.1],
            'subsample': [0.7, 1.0],
            'colsample_bytree': [0.7, 1.0]
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)
