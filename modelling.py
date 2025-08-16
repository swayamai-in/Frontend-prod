# Core libraries
import os
import time
import pandas as pd
from collections import Counter

# Scikit-learn imports
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score,
    calinski_harabasz_score, silhouette_score, davies_bouldin_score,
    make_scorer
)
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score, roc_curve, auc, precision_score, recall_score, mean_squared_error, mean_absolute_error, r2_score, make_scorer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.cluster import KMeans, DBSCAN, AffinityPropagation, AgglomerativeClustering
from sklearn.metrics import homogeneity_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR

# Gensim imports
import gensim
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

class ClusterModel:
    def __init__(self) -> None:
        pass

    def check_skewness(self, labels):
        """
        Check if any cluster contains more than 60% of the data points.
        
        Args:
            labels: Array of cluster labels
        Returns:
            1 if skewed, 0 if not skewed
        """
        count = Counter(labels)
        total_points = len(labels)
        return 1 if any(count[c]/total_points > 0.6 for c in count) else 0

    def KMeans(self, Data, Results, DM, reduced_embeddings, min, max):
        Kmeans_kwargs = {
            "init": "k-means++",
            "n_init": 10,
            "max_iter": 300,
            "random_state": 42,
        }

        ch_score_list = []
        sh_score_list =[]
        db_score_list =[]
        skew_flag_list =[]
        models_name =[]
        for k in range(min, max):
            mbk = KMeans(n_clusters=k,**Kmeans_kwargs)
            labels = mbk.fit_predict(reduced_embeddings)
            skew_flag_list. append(self.check_skewness(labels))
            ch_score = calinski_harabasz_score(reduced_embeddings, labels)
            sh_score = silhouette_score(reduced_embeddings, labels)
            db_score = davies_bouldin_score(reduced_embeddings, labels)
            ch_score_list.append(ch_score)
            sh_score_list.append(sh_score)
            db_score_list.append(db_score)
            models_name.append(f"KMeans_{k}" +str(DM))
            Data.loc[:, f"KMeans_{k}"+str(DM)] = labels
        df = pd.DataFrame({
            "Model": models_name,
            "CH_Score": ch_score_list,
            "SH_Score": sh_score_list,
            "DB_Score": db_score_list,
            "Skew_Flag": skew_flag_list
        })
        Results = pd.concat([Results, df], ignore_index=True)
        time.sleep(5)
        return Data, Results
    
    def agglomerative_clustering(self, Data, Results, DM, reduced_embeddings, min, max):
        ch_score_list = []
        sh_score_list =[]
        db_score_list =[]
        skew_flag_list =[]
        models_name =[]
        for k in range(min, max):
            model = AgglomerativeClustering(n_clusters=k)
            labels = model.fit_predict(reduced_embeddings)
            skew_flag_list.append(self.check_skewness(labels))
            ch_score = calinski_harabasz_score(reduced_embeddings, labels)
            sh_score = silhouette_score(reduced_embeddings, labels)
            db_score = davies_bouldin_score(reduced_embeddings, labels)
            ch_score_list.append(ch_score)
            sh_score_list.append(sh_score)
            db_score_list.append(db_score)
            models_name.append(f"Agglomerative_{k}" +str(DM))
            Data.loc[:, f"Agglomerative_{k}"+str(DM)] = labels
        df = pd.DataFrame({
            "Model": models_name,
            "CH_Score": ch_score_list,
            "SH_Score": sh_score_list,
            "DB_Score": db_score_list,
            "Skew_Flag": skew_flag_list
        })
        Results = pd.concat([Results, df], ignore_index=True)
        time.sleep(5)
        return Data, Results
    
    def dbscan(self, Data, Results, DM, reduced_embeddings, eps, min_samples):
        model = DBSCAN(eps=0.5, min_samples=2, n_jobs=-1).fit(reduced_embeddings)
        labels = model.labels_
        n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"Estimated number of clusters: {n_clusters_}")
        if len(set(labels)) == 1:
            print("All points are in one cluster, skipping DBSCAN.")
            return Data, Results
        skew_flag = self.check_skewness(labels)
        ch_score = calinski_harabasz_score(reduced_embeddings, labels)
        sh_score = silhouette_score(reduced_embeddings, labels)
        db_score = davies_bouldin_score(reduced_embeddings, labels)
        Data.loc[:, f"DBSCAN_{DM}"] = labels
        df = pd.DataFrame({
            "Model": [f"DBSCAN_{DM}" + str(n_clusters_)],
            "CH_Score": [ch_score],
            "SH_Score": [sh_score],
            "DB_Score": [db_score],
            "Skew_Flag": [skew_flag]
        })
        Results = pd.concat([Results, df], ignore_index=True)
        time.sleep(5)
        return Data, Results
    
    def affinity_propagation(self, Data, Results, DM, reduced_embeddings):
        model = AffinityPropagation().fit(reduced_embeddings)
        labels = model.labels_
        n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"Estimated number of clusters: {n_clusters_}")
        if len(set(labels)) == 1:
            print("All points are in one cluster, skipping Affinity Propagation.")
            return Data, Results
        skew_flag = self.check_skewness(labels)
        ch_score = calinski_harabasz_score(reduced_embeddings, labels)
        sh_score = silhouette_score(reduced_embeddings, labels)
        db_score = davies_bouldin_score(reduced_embeddings, labels)
        Data.loc[:, f"Affinity_Propagation_{DM}"] = labels
        df = pd.DataFrame({
            "Model": [f"Affinity_Propagation_{DM}" + str(n_clusters_)],
            "CH_Score": [ch_score],
            "SH_Score": [sh_score],
            "DB_Score": [db_score],
            "Skew_Flag": [skew_flag]
        })
        Results = pd.concat([Results, df], ignore_index=True)
        time.sleep(5)
        return Data, Results
    

class Classification:
    output_folder = None

    def __init__(self) -> None:
        self.skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        

    def set_output_folder(self, Output_folder):
        """Set and create output directory if it doesn't exist."""
        self.output_folder = Output_folder
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def _evaluate_model_with_grid_search(self, model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name):
        scoring_metrics = {
            'accuracy': make_scorer(accuracy_score),
            'f1': make_scorer(f1_score, average='weighted'),
            'precision': make_scorer(precision_score, average='weighted'),
            'recall': make_scorer(recall_score, average='weighted')
        }

        grid_search = GridSearchCV(model, param_grid, scoring=scoring_metrics, refit='f1', cv=self.skf, n_jobs=-1)
        grid_search.fit(X, y)

        scores = pd.DataFrame(grid_search.cv_results_)
        scores["Model Name"] = model_name
        cols_of_interest = ["Model Name", "params"]
        # include only existing mean_test_* columns
        for metric in scoring_metrics.keys():
            colname = f"mean_test_{metric}"
            if colname in scores.columns:
                cols_of_interest.append(colname)

        cols_to_keep = [c for c in cols_of_interest if c in scores.columns]
        scores = scores[cols_to_keep]
        mean_cols = [f"mean_test_{metric}" for metric in scoring_metrics.keys() if f"mean_test_{metric}" in scores.columns]
        scores["average_score"] = scores[mean_cols].mean(axis=1) if mean_cols else 0.0
        Results = pd.concat([Results, scores], ignore_index=True)

        # Use the refit estimator for predictions
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)

        validation_scores = [
            accuracy_score(y_test, y_pred),
            f1_score(y_test, y_pred, average='weighted'),
            precision_score(y_test, y_pred, average='weighted'),
            recall_score(y_test, y_pred, average='weighted')
        ]

        validation_entry = [
            model_name,
            str(grid_search.best_params_) if hasattr(grid_search, 'best_params_') else "{}",
            *validation_scores,
            sum(validation_scores) / len(validation_scores)
        ]
    validation_Results.loc[len(validation_Results)] = validation_entry

    output_pkl_file = os.path.join(self.output_folder, f"{model_name}_model.pkl")
    joblib.dump(best_model, output_pkl_file)
    return Results, validation_Results
    
    def logistic_regression(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = LogisticRegression(max_iter=1000)
        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'solver': ['liblinear', 'saga'],
            'penalty': ['l2', 'none'],
            'multi_class': ['auto', 'ovr', 'multinomial'],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)


    def multinomial_naive_bayes(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = MultinomialNB()
        param_grid = {
            'alpha': [0.01, 0.1, 1, 10],
            'fit_prior': [True, False],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)       

    def support_vector_machine(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = SVC(probability=True)
        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'kernel': ['linear', 'rbf', 'poly'],
            'gamma': ['scale', 'auto'],
            'degree': [2, 3, 4],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)     

    def random_forest_classifier(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = RandomForestClassifier(random_state=42)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['auto', 'sqrt'],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)        
    
    def xgboost_classifier(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)
    
class Regression:
    output_folder = None

    def __init__(self) -> None:
        self.skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def set_output_folder(self, Output_folder):
        """Set and create output directory if it doesn't exist."""
        self.output_folder = Output_folder
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def _evaluate_model_with_grid_search(self, model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name):
        scoring_metrics = {
            'mse': make_scorer(mean_squared_error),
            'mae': make_scorer(mean_absolute_error),
            'r2': make_scorer(r2_score)
        }

        grid_search = GridSearchCV(model, param_grid, scoring=scoring_metrics, refit='r2', cv=self.skf, n_jobs=-1)
        grid_search.fit(X, y)

        scores = pd.DataFrame(grid_search.cv_results_)
        scores["Model Name"] = model_name
        cols_of_interest = ["Model Name", "params"]
        for metric in scoring_metrics.keys():
            colname = f"mean_test_{metric}"
            if colname in scores.columns:
                cols_of_interest.append(colname)

        cols_to_keep = [c for c in cols_of_interest if c in scores.columns]
        scores = scores[cols_to_keep]
        mean_cols = [f"mean_test_{metric}" for metric in scoring_metrics.keys() if f"mean_test_{metric}" in scores.columns]
        scores["average_score"] = scores[mean_cols].mean(axis=1) if mean_cols else 0.0
        Results = pd.concat([Results, scores], ignore_index=True)
        # For regression, check r2 present and use the refit estimator for predictions
        if "mean_test_r2" in scores.columns:
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test)

            validation_scores = [
                mean_squared_error(y_test, y_pred),
                mean_absolute_error(y_test, y_pred),
                r2_score(y_test, y_pred)
            ]

            validation_entry = [
                model_name,
                str(grid_search.best_params_) if hasattr(grid_search, 'best_params_') else "{}",
                *validation_scores,
                sum(validation_scores) / len(validation_scores)
            ]
            validation_Results.loc[len(validation_Results)] = validation_entry

            output_pkl_file = os.path.join(self.output_folder, f"{model_name}_model.pkl")
            joblib.dump(best_model, output_pkl_file)
        else:
            raise KeyError("mean_test_r2 not found in scores DataFrame. Please check the model and parameter grid.")

        return Results, validation_Results
    
    def linear_regression(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = LinearRegression()
        param_grid = {
            'fit_intercept': [True, False],
            'normalize': [True, False],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)
    
    def decision_tree_regressor(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = DecisionTreeRegressor(random_state=42)
        param_grid = {
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['auto', 'sqrt'],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)
    def random_forest_regressor(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = RandomForestRegressor(random_state=42)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['auto', 'sqrt'],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)  
    
    def xgboost_regressor(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = XGBRegressor(use_label_encoder=False, eval_metric='rmse')
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)   

    def support_vector_regressor(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = SVR()
        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'kernel': ['linear', 'rbf', 'poly'],
            'gamma': ['scale', 'auto'],
            'degree': [2, 3, 4],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)  

    def bayesian_ridge_regressor(self, X, y, X_test, y_test, Results, validation_Results, model_name):
        model = BayesianRidge()
        param_grid = {
            'alpha_1': [1e-6, 1e-5, 1e-4],
            'alpha_2': [1e-6, 1e-5, 1e-4],
            'lambda_1': [1e-6, 1e-5, 1e-4],
            'lambda_2': [1e-6, 1e-5, 1e-4],
        }
        return self._evaluate_model_with_grid_search(model, param_grid, X, y, X_test, y_test, Results, validation_Results, model_name)  

class CodeSimilarity:
    def __init__(self, tokenizer):
        self.word_tokenizer = tokenizer

    def line_similarity(self, df, source_code):
        results = df.apply(lambda row: self.calculate_line_similarity(source_code[row["File1"]].splitlines(), 
                                                                    source_code[row["File2"]].splitlines()), axis=1, result_type='expand')
        df["Commonm Lines"] = results[0]
        df["CodeLinesFile1"] = results[1]
        df["CodeLinesFile2"] = results[2]
        df["Similarity"] = round(results[3]*100,2)
        
    def calculate_line_similarity(self, lines1, lines2):
        tokenized_lines1 = [tuple(self.word_tokenizer(line)) for line in lines1]
        tokenized_lines2 = [tuple(self.word_tokenizer(line)) for line in lines2]
        counter1 = Counter(tokenized_lines1)
        counter2 = Counter(tokenized_lines2)
        common_lines_count = sum((counter1 & counter2).values())
        total_lines1 = len(lines1)
        total_lines2 = len(lines2)

        similarity_ratio1 = common_lines_count / total_lines1 if total_lines1 else 0
        similarity_ratio2 = common_lines_count / total_lines2 if total_lines2 else 0
        min_ratio = min(similarity_ratio1, similarity_ratio2)
        return common_lines_count, total_lines1, total_lines2, min_ratio
