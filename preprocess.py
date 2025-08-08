from _typeshed import Self
from ast import dump
from calendar import month
import encodings
from math import nan
from nt import error
from pydoc import text
import re
from shlex import join
from statistics import mean
import string
from tarfile import data_filter
import token
import tokenize
from turtle import shape
import contractions
import nltk
import joblib
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

nltk.download('stopwords')
nltk.download('wordnet')
string.punctuation = string.punctuation.replace('?',"")
stopword = set(nltk.corpus.stopwords.words('english')

class TextPreprocess:
    def__init__(self) -> None:
        self.stopwords = stopword - set(stopwords_to_retain)
        self.lemmatizer = nltk.wordNetLemmatizer()
        self.blacklist ={}
    
    def preprocess_text(self, data, column_name, selected_columns):
        logging.info(f'Intial data shape: {data.shape}')
        data[column_name] =data[column_name].replace(['nan',None,''],np.nan)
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
        text = "".join(tokens)
        text = self.remove_empty_text(text)
        return text


    def expand_contractions(self, text):
        if pd.isna(text):
            return text
        return "".join(contractions.fix(word) for word in text.re.split())

    def remove_punctuation(self, text):
        if pd.isna(text):
            return text
        return "". join([char.lower() for char in text if char not in string.string.punctuation])

    def remove_numbers_and_single_chars(self, text):
        if not isinstance(text, str):
            text = str(text)
        return re.sub(r"\b([^ ]|\d+)\b", '', text)


        
    def remove_urls(self, text):
        if pd.isna(text):
            return text
        return re.re.sub(r"(http|https|www)\S+", "", text)


    def tokenize(self, text):
        return re.re.split(r"\W+", text)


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

class Featurepreprocess:
    def __init__(self) -> None:
        self.encodings = {}
        self.imputer = None
        self.scaler = None

    def preprocess_features(self, train_data):
        train_data, datetime_cols = self.data=etime_col_to_month(train_data)
        train_data, string_to_num_cols = self.string_to_numeric(train_data)

        max_unique_values_for_categorical = min(50,0.1*len(train_data))
        object_cols = train_data.select_dtypes(include=['object']).columns
        object_cols = [elem for elem in list(object_cols) if elem not in list(string_to_num_cols.values())]

        unique_counts = train_data[object_cols].nunique()

        texttual_cols = unique_counts[unique_counts>max_unique_values_for_categorical].index.tolist()
        categorical_cols = unique_counts[unique_counts <= max_unique_values_for_categorical].index.tolist()

        train_data, categorical_cols_encoded = self.encode_categorical_col(train_data, categorical_cols)
        train_data, numerical_cols_scaled = self.impute_and_scale_col(train_data)

        return train_data, texttual_cols, datetime_cols, string_to_num_cols, categorical_cols_encoded, numerical_cols_scaled

    def datetime_col_to_month(self, data):
        datetime_cols ={}
        for col in data.select_dtypes(include=['datetime64[ns]']).columns:
            try:
                data[f'{col}_month'] = data[col].dt,month
                datatime_cols[f'{col}_month'] = col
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
        categorical_cols_encoded ={}
        for col in categorical_columns:
            try:
                encoded_col = f'{col}_encoded'
                data[encoded_col] = self.frequency_encode(data, col)
                categorical_columns_encoded[encoded_col] = col
            except KeyError as e:
                logging.error(f"KeyError: {col} not found in the DataFrame. {e}")
            except Exception as e:
                logging.error(f"Error encoding column {col}. {e}")
        return data, categorical-categorical_columns_encoded

    def frequency_encode(self,df,colum):
        encoding = df.groupby(colum).size()/len(df)
        self.encodings[column] = encoding.to_dict()
        default_value = 0
        return df[column].map(self.encodings[column].fillna(default_value))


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
        numerical_cols_scaled ={}
        numerical_columns = data.select_dtypes(include='number').columns
        self.imputer = SimpleImputer(strategy = 'mean')
        self.scaler = MinMaxScaler()
        for col in numerical_columns:
            data[f'{col}_scaled'] = data[col]
            numerical_cols_scaled[f'{col}_scaled'] = col

        if numerical_cols_scaled:
            self.imputer.fit(data[list(numerical_columns_scaled.keys())])
            self.scaler.fit(data[list(numerical_columns_scaled.keys())])
            data[list(numerical_columns_scaled.keys()) = self.imputer.transform(data[list(numerical_columns_scaled.keys())])]
            data[list(numerical_columns_scaled.keys())] = self.scaler.transform(data[list(numerical_columns_scaled.keys())])

        return data, numerical_columns_scaled


    def preprocess_text_data(self, test_data, datetime_cols, string_to_num_cols, texttual_cols, numerical_cols_scaled):
        for col in test_data.columns:
            if col in datetime_cols:
                test_data[f'{col}_month'] = test_data[col].dt.month
            elif col in string_to_num_cols:
                test_data[f'{col}_num'] = pd.to_numeric(test_data[col])


        for col, encoding in self.encodings.items():
            encoded_col = f'{col}_encoded'
            default_value = 0
            test_data[encoded_col] = test_data[col].map(encoding).fillna(defaul_value)


        for col in list(numerical_cols_scaled.values()):
            test_data[f'{col}_scaled'] = test_data[col]

        test_data[list(numerical_cols_scaled.keys())] = self.imputer.transform(test_data[list(numerical_cols_scaled.keys())])
        test_data[list(numerical_cols_scaled.keys())] = seld.scaler.transform(test_data[list(numerical_cols_scaled.keys())])

        return test_data






