import os
import shutil
import configparser
import logging
import traceback
import pickle
import uuid
import pandas as pd
import portalocker
import time

class FileSystemSession(SessionMixin):
    def init (self, data)
        self.data = data

class FileSystemSessionInterface:
    def __init__(self, session_dir):
        self.session_dir = session_dir
        if not os.path.exists(session_dir):
            os.makedirs(session_dir)    
 
    def open_session(self, app, request):
        logging.info('open session with lock.')
        session_id = request.cookies.get(app.session_cookie_name)
        if not session_id:
            return FileSystemSession({})')
        session_file = os.path.join(self.session_dir, session_id)
        if os.path.exists(session_file):
            with open(session_file, 'rb') as f:
                data = pickle.load(f)
                portalocker.unlock(f)
                return FileSystemSession(data)
        return FileSystemSession({})

    def save_session(self, app, session, response):
        logging.info('save session with lock.')
        session_id = request.cookies.get(app.session_cookie_name)
        if not session_id:
            session_id = str(uuid.uuid4())
            response.set_cookie(app.session_cookie_name, session_id)
        
        session_file = os.path.join(self.session_dir, session_id)

        with open(self.session_file, 'wb') as f:
            portalocker.lock(f, portalocker.LOCK_EX)
            pickle.dump(dict(session), f)
            portalocker.unlock(f)

def preprocess_docs(docs, tokenizer, threshold, token_max_length):
    """
    Preprocess the documents by tokenizing and filtering based on a threshold.
    """
    long_docs =[]
    short_docs = []
    long_docs_indices = []
    short_docs_indices = []
    for i, doc in enumerate(docs):
        if doc:
            tokens = tokenizer.tokenize(str(doc))
            if len(tokens) >= threshold:
                truncated_doc =tokenizer.convert_tokens_to_string(tokens[:token_max_length])
                long_docs.append(truncated_doc)
                long_docs_indices.append(i)
            else:
                short_docs.append(doc)
                short_docs_indices.append(i)
        else:
            short_docs = append(doc)
            short_docs_indices.append(i)
    return long_docs, short_docs, long_docs_indices, short_docs_indices    

def safe_summarizer(text, tokenizer, summarizer, threshold=100, max_length=1024, min_length=100):
    """
    Safely summarize the text using the provided summarizer.
    """
    if text:
        text = str(text)
        tokens = tokenizer.tokenize(text)
        if len(tokens) > threshold:
            try:
                summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
                return summary[0]['summary_text']
            except Exception as e:
                logging.error(f"Error during summarization: {e}")
                return text
        else:
            return text
    else:
        return ""
    
def get_new_column_name(df, name='Summary'):
    """
    Generate a new column name by appending a number if the name already exists.
    """
    if name not in df.columns:
        return name
    else:
        i = 1
        new_name = f"{name}_{i}"
        while new_name in df.columns:
            i += 1
            new_name = f"{name}_{i}"
        return new_name
    
def  get_regression_type(job_folder):
    """
    Determine the regression type based on the job folder name.
    """
    config = configparser.ConfigParser()
    config_file = os.path.join(job_folder, 'ssmp.conf')
    config.read(configpath)

    return config['DEFAULT'].get('regression_type', 'default')  

def check_missing_data(file_path, field_name):
    """
    Check if the specified field has missing data in the CSV file.
    """
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Please provide a CSV or Excel file.")
    
    missing_data = df[field_name].isnull() | df[field_name].eq('')
    missing_indicies = df[missing_data].index.tolist()
    return missing_indicies.any(), missing_indicies

def copy_deployment_collaterals(source_dir, target_dir):
    deployment_scripts_folder = os.getcwd()
    requirements_folder = os.path.join(os.getcwd(), 'requirements')
    collaterals = {
        "NLP Classification":{
            "deployment_scripts": "deployment_script.py",
            "requirements": "requirements.txt"
        },
        "NON NLP Classification":{
            "deployment_scripts": "deployment_script_non_nlp.py",
            "requirements": "requirements.txt"
        },
        "NLP Regression":{
            "deployment_scripts": "deployment_script_regression.py",
            "requirements": "requirements.txt"
        },
        "NON NLP Regression":{
            "deployment_scripts": "deployment_script_regression_non_nlp.py",
            "requirements": "requirements.txt"
        },
        "Mixed Regression":{
            "deployment_scripts": "deployment_script_regression.py",
            "requirements": "requirements.txt"
        },
        "Unsupervised Anomaly Detection":{
            "deployment_scripts": "deployment_script_unsupervised_anomaly_detection.py",
            "requirements": "requirements.txt"
        },
        "Supervised Anomaly Detection":{
            "deployment_scripts": "deployment_script_supervised_anomaly_detection.py",
            "requirements": "requirements.txt"
        },
        "DL Classification":{
            "deployment_scripts": "deployment_script_dl_classification.py",
            "requirements": "requirements.txt"
        },
        "Forecasting":{
            "deployment_scripts": "deployment_script_forecasting.py",
            "requirements": "requirements.txt"
        },

    }

    if model not in collaterals:
        raise ValueError(f"Unsupported model type: {model}. Supported models are: {', '.join(collaterals.keys())}")
    
    deployment_script = collaterals[model]["deployment_scripts"]
    src_deployment_script = os.path.join(deployment_scripts_folder, deployment_script)
    dest_deployment_script = os.path.join(output_folder, "deployment_script.py")
    shutil.copy(src_deployment_script, dest_deployment_script)

    requirements = collaterals[model]["requirements"]
    src_requirements = os.path.join(requirements_folder, requirements)  
    dest_requirements = os.path.join(output_folder, "requirements.txt")
    shutil.copy(src_requirements, dest_requirements)