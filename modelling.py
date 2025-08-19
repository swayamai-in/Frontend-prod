# Core libraries
import os
import logging
import traceback
import numpy as np
import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier  # type: ignore[import-not-found]
except Exception:
    XGBClassifier = None
    logging.warning("xgboost is not installed or failed to import; disabling xgboost_classifier.")
import pandas as pd
from sklearn.cluster import KMeans as SklearnKMeans, AgglomerativeClustering, DBSCAN, AffinityPropagation
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import sparse as _sparse
class ClusterModel:
    def __init__(self) -> None:
        pass

    def check_skewness(self, labels):
        return pd.Series(labels).value_counts(normalize=True).to_dict()

    def _calculate_scores(self, data, labels):
        """Helper to calculate clustering scores, returns tuple of scores."""
        try:
            if len(np.unique(labels)) > 1:
                sil = silhouette_score(data, labels)
                cal = calinski_harabasz_score(data, labels)
                dav = davies_bouldin_score(data, labels)
                return sil, cal, dav
        except Exception as e:
            logging.warning(f"Could not calculate scores: {e}")
        return np.nan, np.nan, np.nan

    def _to_dense(self, X):
        return X.toarray() if _sparse.issparse(X) else np.asarray(X)

    def KMeans(self, df, results, DM, reduced_embeddings, min_k, max_k, name_suffix: str = ""):
        """Perform KMeans clustering for a range of k values."""
        logging.info("Running KMeans clustering...")
        re = self._to_dense(reduced_embeddings)
        # ensure numeric ndarray and suitable shape
        try:
            re = np.asarray(re, dtype=float)
        except Exception:
            logging.warning("KMeans: could not coerce reduced_embeddings to float ndarray; attempting nan_to_num fallback")
            try:
                re = np.nan_to_num(np.asarray(re), nan=0.0, posinf=1e6, neginf=-1e6)
            except Exception:
                logging.exception("KMeans: failed to coerce embeddings to numeric array")
                return df, results

        if re.ndim == 1:
            re = re.reshape(-1, 1)

        # replace inf/nan with finite numbers to avoid sklearn errors
        if np.isnan(re).any() or np.isinf(re).any():
            re = np.nan_to_num(re, nan=0.0, posinf=1e6, neginf=-1e6)

        n_samples = re.shape[0]
        max_possible_k = max(1, min(max_k, n_samples))
        for k in range(min_k, max_possible_k + 1):
            try:
                if k <= 0 or k > n_samples:
                    logging.warning(f"Skipping KMeans for k={k} due to dataset size")
                    continue
                logging.debug(f"KMeans: running k={k} on data shape={re.shape} dtype={re.dtype} nan_count={np.isnan(re).sum()} uniq_rows={np.unique(re, axis=0).shape[0] if re.size>0 else 0}")
                model = SklearnKMeans(n_clusters=k, random_state=42, n_init=10)
                labels = model.fit_predict(re)
                sil, cal, dav = self._calculate_scores(re, labels)
                skew = self.check_skewness(labels)
                n_clusters = len(np.unique(labels))
                model_name = f"KMeans (k={k}){(' ' + name_suffix) if name_suffix else ''}"
                results.loc[len(results)] = [model_name, sil, cal, dav, 1 if any(v > 0.9 for v in skew.values()) else 0, n_clusters]
                df[model_name] = labels
            except Exception as e:
                # Log full traceback and write a fallback results row with failure markers
                logging.exception(f"KMeans failed for k={k}: {e}")
                # Try a compatibility fallback with n_init='auto' (sklearn compatibility)
                try:
                    logging.debug(f"KMeans fallback: retrying k={k} with n_init='auto'")
                    model = SklearnKMeans(n_clusters=k, random_state=42, n_init='auto')
                    labels = model.fit_predict(re)
                    sil, cal, dav = self._calculate_scores(re, labels)
                    skew = self.check_skewness(labels)
                    n_clusters = len(np.unique(labels))
                    model_name = f"KMeans (k={k}){(' ' + name_suffix) if name_suffix else ''}"
                    results.loc[len(results)] = [model_name, sil, cal, dav, 1 if any(v > 0.9 for v in skew.values()) else 0, n_clusters]
                    df[model_name] = labels
                    continue
                except Exception as e2:
                    logging.exception(f"KMeans fallback also failed for k={k}: {e2}")
                # create fallback labels to keep dataframe shape consistent
                try:
                    fallback_labels = np.full(n_samples, -1, dtype=int)
                    df[f"KMeans (k={k}){(' ' + name_suffix) if name_suffix else ''}"] = fallback_labels
                except Exception:
                    logging.exception("Failed to insert fallback labels for failed KMeans run")
                # append a results row indicating failure (NaNs for scores)
                model_name = f"KMeans (k={k}){(' ' + name_suffix) if name_suffix else ''}"
                results.loc[len(results)] = [model_name, np.nan, np.nan, np.nan, 1, 0]
        return df, results

    def agglomerative_clustering(self, df, results, DM, reduced_embeddings, name_suffix: str = ""):
        """Perform AgglomerativeClustering for a range of n_clusters.

        Uses cosine distance with average linkage by default to mitigate high-dim collapse.
        Falls back to sklearn's older 'affinity' API if needed.
        """
        logging.info("Running Agglomerative clustering...")
        re = self._to_dense(reduced_embeddings)
        n_samples = re.shape[0]
        max_k = min(15, max(2, n_samples))
        for k in range(2, max_k + 1):  # Default range from 2 to min(15,n_samples)
            try:
                if k <= 0 or k > n_samples:
                    logging.warning(f"Skipping Agglomerative for k={k} due to dataset size")
                    continue
                # Prefer cosine distance with average linkage for text embeddings
                model = AgglomerativeClustering(n_clusters=k, linkage='average', metric='cosine')
                labels = model.fit_predict(re)
                sil, cal, dav = self._calculate_scores(re, labels)
                skew = self.check_skewness(labels)
                n_clusters = len(np.unique(labels))
                model_name = f"Agglomerative (k={k}){(' ' + name_suffix) if name_suffix else ''}"
                results.loc[len(results)] = [model_name, sil, cal, dav, 1 if any(v > 0.9 for v in skew.values()) else 0, n_clusters]
                df[model_name] = labels
            except Exception as e:
                logging.error(f"AgglomerativeClustering failed for k={k}: {e}")
        return df, results

    def dbscan(self, df, results, DM, reduced_embeddings, min_samples, name_suffix: str = "", metric: str = "cosine"):
        """Perform DBSCAN clustering with a robust eps heuristic and cosine metric by default."""
        logging.info("Running DBSCAN clustering...")
        try:
            re = self._to_dense(reduced_embeddings)
            from sklearn.neighbors import NearestNeighbors
            n_samples = re.shape[0]
            k = max(1, min(min_samples, max(1, n_samples - 1)))
            try:
                nn = NearestNeighbors(n_neighbors=k, metric=metric)
            except Exception:
                # Fallback to euclidean if cosine not supported
                metric = 'euclidean'
                nn = NearestNeighbors(n_neighbors=k, metric=metric)
            nn.fit(re)
            distances, _ = nn.kneighbors(re)
            # Use 95th percentile of k-distances as eps (more robust than mean)
            kth = distances[:, -1] if distances.size > 0 else np.array([0.5])
            eps = float(np.percentile(kth, 95))
            # Clip eps to sensible range depending on metric
            if metric == 'cosine':
                eps = float(np.clip(eps, 1e-6, 0.8))
            else:
                eps = float(np.clip(eps, 1e-6, np.inf))

            model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
            labels = model.fit_predict(re)
            sil, cal, dav = self._calculate_scores(re, labels)
            skew = self.check_skewness(labels)
            unique_labels = set(labels)
            n_clusters = len(unique_labels - {-1})  # exclude noise label
            model_name = f"DBSCAN{(' ' + name_suffix) if name_suffix else ''}"
            results.loc[len(results)] = [model_name, sil, cal, dav, 1 if any(v > 0.9 for v in skew.values()) else 0, n_clusters]
            df[model_name] = labels
        except Exception as e:
            logging.error(f"DBSCAN failed: {e}")
        return df, results

    def affinity_propagation(self, df, results, DM, reduced_embeddings, name_suffix: str = ""):
        """Perform AffinityPropagation clustering."""
        logging.info("Running Affinity Propagation clustering...")
        re = self._to_dense(reduced_embeddings)
        try:
            model = AffinityPropagation()
            labels = model.fit_predict(re)
            sil, cal, dav = self._calculate_scores(re, labels)
            skew = self.check_skewness(labels)
            n_clusters = len(np.unique(labels))
            model_name = f"AffinityPropagation{(' ' + name_suffix) if name_suffix else ''}"
            results.loc[len(results)] = [model_name, sil, cal, dav, 1 if any(v > 0.9 for v in skew.values()) else 0, n_clusters]
            df[model_name] = labels
        except Exception as e:
            logging.error(f"AffinityPropagation failed: {e}")
        return df, results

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
        if XGBClassifier is None:
            logging.warning("Skipping XGBoost: xgboost package not available.")
            return Results, validation_Results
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
