import re
import string
import logging
import pandas as pd
import numpy as np
import joblib
import contractions
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Stopwords source with safe fallback (avoid downloading at import time)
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
    def __init__(self, stopwords_to_retain: set[str] | None = None) -> None:
        retained = stopwords_to_retain or set()
        self.stopwords = STOPWORDS - retained
        self.lemmatizer = WordNetLemmatizer()
        self.blacklist: set[str] = set()
    
    def preprocess_text(self, data, column_name, selected_columns):
        logging.info(f'Initial data shape: {data.shape}')
        data[column_name] = data[column_name].replace(['nan', None, ''], np.nan)
        data['Cleaned_data'] = data[column_name].apply(self.preprocess_text_steps)
        selected_columns.append('Cleaned_data')
        logging.info(f'Data shape after cleaning: {data.shape}')
        data.dropna(subset=selected_columns, inplace=True)
        logging.info(f'Data shape after dropping NaNs: {data.shape}')
        return data


    def preprocess_text_steps(self, text):
        if pd.isna(text):
            return np.nan
        text = self.remove_numbers_and_single_chars(text)
        text = self.expand_contractions(text)
        text = self.remove_punctuation(text)
        text = self.remove_urls(text)
        text = text.lower()
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize_tokens(tokens)
        tokens = self.remove_blacklisted(tokens)
        tokens = tokens[:512]
        text = ' '.join(tokens)
        text = self.remove_empty_text(text)
        return text


    def expand_contractions(self, text: str) -> str:
        if pd.isna(text):
            return text
        return contractions.fix(text)

    def remove_punctuation(self, text: str) -> str:
        if pd.isna(text):
            return text
        return ''.join(ch for ch in text if ch not in CUSTOM_PUNCT)

    def remove_numbers_and_single_chars(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        text = re.sub(r"\d+", " ", text)
        return re.sub(r"\b\w\b", " ", text)


        
    def remove_urls(self, text):
        if pd.isna(text):
            return text
        return re.sub(r'https?://\S+|www\.\S+', '', text)


    def tokenize(self, text: str):
        return [t for t in re.split(r"\W+", text) if t]


    def remove_stopwords(self, tokens):
        return[token for token in tokens if token not in self.stopwords]

    def lemmatize_tokens(self, tokens):
        return [self.lemmatizer.lemmatize(token) for token in tokens]


    def remove_blacklisted(self, tokens):
        return [token for token in tokens if token not in self.blacklist]


    def remove_empty_text(self, text):
        if pd.isna(text) or text.strip() == "":
            return np.nan
        return text

class FeaturePreprocess:
    def __init__(self) -> None:
        self.encodings = {}
        self.imputer = None
        self.scaler = None

    def preprocess_features(self, train_data):
        train_data, datetime_cols = self.datetime_col_to_month(train_data)
        train_data, string_to_num_cols = self.string_to_numeric(train_data)

        max_unique_values_for_categorical = (int(min(50, 0.1 * len(train_data))))
        object_cols = train_data.select_dtypes(include=['object']).columns
        object_cols = [elem for elem in list(object_cols) if elem not in list(string_to_num_cols.values())]

        unique_counts = train_data[object_cols].nunique()

        textual_cols = unique_counts[unique_counts > max_unique_values_for_categorical].index.tolist()
        categorical_cols = unique_counts[unique_counts <= max_unique_values_for_categorical].index.tolist()

        train_data, categorical_cols_encoded = self.encode_categorical_col(train_data, categorical_cols)
        train_data, numerical_cols_scaled = self.impute_and_scale_col(train_data)

        return train_data, textual_cols, datetime_cols, string_to_num_cols, categorical_cols_encoded, numerical_cols_scaled

    def datetime_col_to_month(self, data):
        datetime_cols ={}
        for col in data.select_dtypes(include=['datetime64[ns]']).columns:
            try:
                data[f'{col}_month'] = data[col].dt.month
                datetime_cols[f'{col}_month'] = col
            except:
                pass

        return data, datetime_cols


    def string_to_numeric(self, data):
        string_to_num_cols = {}
        for col in data.select_dtypes(include=['object']).columns:
            try:
                data[f'{col}_num'] = pd.to_numeric(data[col])
                string_to_num_cols[f'{col}_num'] = col
            except:
                pass
        return data, string_to_num_cols


    def encode_categorical_col(self, data, categorical_columns):
        categorical_cols_encoded = {}
        for col in categorical_columns:
            try:
                encoded_col = f'{col}_encoded'
                data[encoded_col] = self.frequency_encode(data, col)
                categorical_cols_encoded[encoded_col] = col
            except KeyError as e:
                logging.error(f"KeyError: {col} not found in the DataFrame. {e}")
            except Exception as e:
                logging.error(f"Error encoding column {col}. {e}")
        return data, categorical_cols_encoded

    def frequency_encode(self, df, column):
        encoding = df[column].value_counts(normalize=True)
        self.encodings[column] = encoding.to_dict()
        return df[column].map(self.encodings[column]).fillna(0.0)


    def save_encodings(self, file_path_encodings, file_path_imputer=None, file_path_scaler=None):
        if file_path_encodings:
            with open(file_path_encodings, 'wb') as file:
                joblib.dump(self.encodings, file)
        if file_path_imputer:
            with open(file_path_imputer, 'wb') as file:
                joblib.dump(self.imputer, file)

        if file_path_scaler:
            with open(file_path_scaler, 'wb') as file:
                joblib.dump(self.scaler, file)



    def impute_and_scale_col(self, data):
        numerical_cols_scaled = {}
        numerical_columns = data.select_dtypes(include='number').columns
        self.imputer = SimpleImputer(strategy='mean')
        self.scaler = MinMaxScaler()
        for col in numerical_columns:
            scaled_col = f'{col}_scaled'
            data[scaled_col] = data[col]
            numerical_cols_scaled[scaled_col] = col

        if numerical_cols_scaled:
            cols = list(numerical_cols_scaled.keys())
            self.imputer.fit(data[cols])
            self.scaler.fit(data[cols])
            data[cols] = self.imputer.transform(data[cols])
            data[cols] = self.scaler.transform(data[cols])

        return data, numerical_cols_scaled


    def preprocess_text_data(self, test_data, datetime_cols, string_to_num_cols, textual_cols, numerical_cols_scaled):
        # datetime -> month
        for new_col, original_col in datetime_cols.items():
            if original_col in test_data:
                test_data[new_col] = pd.to_datetime(test_data[original_col], errors='coerce').dt.month

        # string -> numeric
        for new_col, original_col in string_to_num_cols.items():
            if original_col in test_data:
                test_data[new_col] = pd.to_numeric(test_data[original_col], errors='coerce')

        # categorical encodings
        for original_col, encoding in self.encodings.items():
            encoded_col = f'{original_col}_encoded'
            if original_col in test_data:
                test_data[encoded_col] = test_data[original_col].map(encoding).fillna(0.0)
            else:
                test_data[encoded_col] = 0.0

        # scale numeric columns
        for scaled_col, original_col in numerical_cols_scaled.items():
            if original_col in test_data:
                test_data[scaled_col] = test_data[original_col]
        cols = [c for c in numerical_cols_scaled.keys() if c in test_data]
        if cols:
            test_data[cols] = self.imputer.transform(test_data[cols])
            test_data[cols] = self.scaler.transform(test_data[cols])

        return test_data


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






