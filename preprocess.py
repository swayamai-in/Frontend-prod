import os
import re
import string
import logging
from typing import List, Tuple, Dict, Optional

import pandas as pd
import numpy as np

from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

# avoid downloading at import time; require environment to have corpora installed.
try:
    from nltk.corpus import stopwords as nltk_stopwords
    STOPWORDS = set(nltk_stopwords.words('english'))
except Exception:
    try:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        STOPWORDS = set(ENGLISH_STOP_WORDS)
    except Exception:
        STOPWORDS = set()

# Do not mutate stdlib punctuation; define a local policy
CUSTOM_PUNCT = string.punctuation.replace('?', '')

class TextPreprocess:
    def __init__(self, stopwords_to_retain: Optional[set] = None) -> None:
        retained = stopwords_to_retain or set()
        self.stopwords = STOPWORDS - retained
        self.lemmatizer = WordNetLemmatizer()
        self.blacklist: set[str] = set()
        logging.getLogger(__name__)

    def preprocess_text(self, data: pd.DataFrame, column_name: str, selected_columns: List[str]) -> pd.DataFrame:
        logging.info(f'Initial data shape: {data.shape}')
        data = data.copy()
        data[column_name] = data[column_name].replace(['nan', None, ''], np.nan)
        data['Cleaned_data'] = data[column_name].apply(self.preprocess_text_steps)
        selected_columns = list(selected_columns) + ['Cleaned_data']
        logging.info(f'Data shape after cleaning: {data.shape}')
        data.dropna(subset=selected_columns, inplace=True)
        logging.info(f'Data shape after dropping NaNs: {data.shape}')
        return data

    def preprocess_text_steps(self, text):
        if pd.isna(text):
            return ''
        if not isinstance(text, str):
            text = str(text)
        text = self.remove_urls(text)
        text = self.expand_contractions(text)
        text = self.remove_numbers_and_single_chars(text)
        text = self.remove_punctuation(text)
        text = text.lower()
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize_tokens(tokens)
        tokens = self.remove_blacklisted(tokens)
        tokens = [t for t in tokens if t.strip()]
        return ' '.join(tokens)

    def expand_contractions(self, text: str) -> str:
        # best-effort: use contractions package if present, else simple replace for common cases
        try:
            import contractions
            return contractions.fix(text)
        except Exception:
            text = re.sub(r"\bcan't\b", "cannot", text, flags=re.I)
            text = re.sub(r"\bn't\b", " not", text, flags=re.I)
            text = re.sub(r"\bI'm\b", "I am", text, flags=re.I)
            return text

    def remove_punctuation(self, text: str) -> str:
        # preserve '?' per original customization
        table = str.maketrans('', '', CUSTOM_PUNCT)
        return text.translate(table)

    def remove_numbers_and_single_chars(self, text: str) -> str:
        # remove standalone single letters and numbers
        text = re.sub(r'\b[a-zA-Z]\b', ' ', text)
        text = re.sub(r'\d+', ' ', text)
        return text

    def remove_urls(self, text):
        return re.sub(r'http\S+|www\.\S+', '', text)

    def tokenize(self, text: str):
        try:
            return word_tokenize(text)
        except Exception:
            # fallback simple split
            return text.split()

    def remove_stopwords(self, tokens):
        return [t for t in tokens if t.lower() not in self.stopwords]

    def lemmatize_tokens(self, tokens):
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def remove_blacklisted(self, tokens):
        if not self.blacklist:
            return tokens
        return [t for t in tokens if t not in self.blacklist]

    def remove_empty_text(self, text):
        return '' if not text else text

class FeaturePreprocess:
    def __init__(self) -> None:
        self.imputer = None
        self.scaler = None
        self.categorical_mappings: Dict[str, Dict] = {}

    def preprocess_features(self, train_data: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str], List[str], Dict[str, Dict], Dict[str, float]]:
        data = train_data.copy()
        textual_cols = [c for c in data.columns if data[c].dtype == object]
        datetime_cols = [c for c in data.columns if np.issubdtype(data[c].dtype, np.datetime64)]
        string_to_num_cols = [c for c in data.columns if data[c].dtype == object and c not in textual_cols]
        # frequency encode categorical-like cols (simple heuristic)
        cat_cols_encoded = {}
        for col in data.select_dtypes(include=['object', 'category']).columns:
            mapping = self.frequency_encode(data, col)
            cat_cols_encoded[col] = mapping
            data[col] = data[col].map(mapping).fillna(0)

        # numeric impute & scale
        num_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            self.imputer = SimpleImputer(strategy='median')
            data[num_cols] = self.imputer.fit_transform(data[num_cols])
            self.scaler = MinMaxScaler()
            data[num_cols] = self.scaler.fit_transform(data[num_cols])

        numerical_cols_scaled = {c: 1.0 for c in num_cols}
        return data, textual_cols, datetime_cols, string_to_num_cols, cat_cols_encoded, numerical_cols_scaled

    def datetime_col_to_month(self, data: pd.DataFrame):
        for c in data.select_dtypes(include=[np.datetime64]).columns:
            data[c + '_month'] = data[c].dt.month
        return data

    def string_to_numeric(self, data: pd.DataFrame):
        # best-effort conversion
        for c in data.columns:
            if data[c].dtype == object:
                try:
                    data[c] = pd.to_numeric(data[c], errors='ignore')
                except Exception:
                    pass
        return data

    def encode_categorical_col(self, data: pd.DataFrame, categorical_columns: List[str]):
        for col in categorical_columns:
            mapping = self.frequency_encode(data, col)
            self.categorical_mappings[col] = mapping
            data[col] = data[col].map(mapping).fillna(0)
        return data

    def frequency_encode(self, df: pd.DataFrame, column: str):
        freq = df[column].value_counts(dropna=False)
        mapping = (freq / len(df)).to_dict()
        return mapping

    def save_encodings(self, file_path_encodings, file_path_imputer=None, file_path_scaler=None):
        import joblib
        joblib.dump(self.categorical_mappings, file_path_encodings)
        if self.imputer and file_path_imputer:
            joblib.dump(self.imputer, file_path_imputer)
        if self.scaler and file_path_scaler:
            joblib.dump(self.scaler, file_path_scaler)

    def impute_and_scale_col(self, data: pd.DataFrame):
        if self.imputer:
            num_cols = data.select_dtypes(include=[np.number]).columns
            data[num_cols] = self.imputer.transform(data[num_cols])
        if self.scaler:
            num_cols = data.select_dtypes(include=[np.number]).columns
            data[num_cols] = self.scaler.transform(data[num_cols])
        return data

    def preprocess_text_data(self, test_data: pd.DataFrame, datetime_cols, string_to_num_cols, textual_cols, numerical_cols_scaled):
        data = test_data.copy()
        # apply basic conversions compatible with train
        data = self.string_to_numeric(data)
        # encode categorical via stored mappings if available
        for col, mapping in self.categorical_mappings.items():
            if col in data.columns:
                data[col] = data[col].map(mapping).fillna(0)
        data = self.impute_and_scale_col(data)
        return data

if __name__ == '__main__':
    # Smoke test
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

    # Build a small DataFrame
    df = pd.DataFrame({
        'text': [
            "I can't believe it's not butter! Visit https://example.com now.",
            "This is a test, with numbers 123 and single letters a b c.",
            None,
        ],
        'category': ['A', 'B', 'A'],
        'when': pd.to_datetime(['2024-01-15', '2024-02-20', '2024-03-10']),
        'value': [1.5, np.nan, 3.0],
    })

    # Text preprocessing
    tp = TextPreprocess()
    df_text = tp.preprocess_text(df.copy(), 'text', selected_columns=['value'])
    print('Cleaned text head:')
    print(df_text[['text', 'Cleaned_data']].head())

    # Feature preprocessing (train)
    fp = FeaturePreprocess()
    train_processed, textual_cols, datetime_cols, str2num_cols, cat_cols_encoded, num_cols_scaled = fp.preprocess_features(df.copy())
    print('\nFeature columns created (train):')
    print('Datetime cols:', datetime_cols)
    print('String->num cols:', str2num_cols)
    print('Categorical encodings:', cat_cols_encoded)
    print('Scaled numeric cols:', num_cols_scaled)

    # Feature preprocessing (test/inference)
    test_processed = fp.preprocess_text_data(df.copy(), datetime_cols, str2num_cols, textual_cols, num_cols_scaled)
    print('\nProcessed test head:')
    print(test_processed.head())






