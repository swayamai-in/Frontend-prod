"""
Deployment script for NLP Clustering (predict on new rows using a persisted estimator).

Usage (PowerShell):
  python deployment_script_clustering_predict.py --input data.csv --output assignments.csv

Expects in the same folder:
  - ssmp.conf with keys:
      model_pkl_file_name (persisted KMeans "Model Name".pkl)
      embedding_name (tfidf_svd|w2v)
      embedding_pkl_file_name (tfidf_vectorizer_ngram1.pkl or word2vec_model.pkl)
      svd_pkl_file_name (only for tfidf_svd)

Notes:
- Currently supports KMeans (predict API). Other algorithms may not support predict.
- The text field used at training is "Cleaned_data"; if missing, we join all object columns.
"""
import os
import sys
import argparse
import configparser
import joblib
import numpy as np
import pandas as pd


def load_config(base_dir: str) -> dict:
    cfg_path = os.path.join(base_dir, 'ssmp.conf')
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    cp = configparser.ConfigParser()
    cp.read(cfg_path)
    d = cp['DEFAULT'] if 'DEFAULT' in cp else {}
    return {
        'model_pkl': d.get('model_pkl_file_name', ''),
        'embedding_name': d.get('embedding_name', ''),
        'embedding_pkl': d.get('embedding_pkl_file_name', ''),
        'svd_pkl': d.get('svd_pkl_file_name', ''),
    }


def load_embeddings(base_dir: str, cfg: dict):
    name = (cfg.get('embedding_name') or '').lower()
    if name.startswith('tfidf'):
        vec_path = os.path.join(base_dir, cfg.get('embedding_pkl', ''))
        if not vec_path or not os.path.exists(vec_path):
            raise FileNotFoundError('TF-IDF vectorizer not found')
        vec = joblib.load(vec_path)
        svd = None
        svd_name = cfg.get('svd_pkl')
        if svd_name:
            svd_path = os.path.join(base_dir, svd_name)
            if os.path.exists(svd_path):
                svd = joblib.load(svd_path)
        return ('tfidf_svd', vec, svd)
    if name.startswith('w2v'):
        w2v_path = os.path.join(base_dir, cfg.get('embedding_pkl', ''))
        if not w2v_path or not os.path.exists(w2v_path):
            raise FileNotFoundError('Word2Vec model not found')
        w2v = joblib.load(w2v_path)
        return ('w2v', w2v, None)
    raise RuntimeError('Unsupported embedding_name for deployment. Use tfidf_svd or w2v.')


def embed_texts(texts: pd.Series, emb_tuple):
    kind, obj, svd = emb_tuple
    if kind == 'tfidf_svd':
        Xs = obj.transform(texts.astype('U'))
        if svd is not None:
            return svd.transform(Xs)
        return Xs.toarray()
    if kind == 'w2v':
        try:
            from nltk.tokenize import word_tokenize
        except Exception:
            word_tokenize = lambda s: s.split()
        feats = []
        model = obj
        for doc in texts:
            toks = word_tokenize(str(doc))
            vecs = [model.wv[w] for w in toks if w in model.wv]
            if vecs:
                arr = np.asarray(vecs, dtype=np.float32)
                feats.append(arr.mean(axis=0))
            else:
                feats.append(np.zeros(model.vector_size, dtype=np.float32))
        return np.asarray(feats)
    raise RuntimeError('Unknown embedding tuple')


def predict_file(input_path: str, output_path: str, base_dir: str | None = None):
    base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(base_dir)
    model_path = os.path.join(base_dir, cfg['model_pkl'])
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Persisted model not found: {model_path}")
    model = joblib.load(model_path)
    emb_tuple = load_embeddings(base_dir, cfg)

    # Read input
    _, ext = os.path.splitext(input_path.lower())
    if ext == '.csv':
        df = pd.read_csv(input_path)
    elif ext in ('.xlsx', '.xls'):
        df = pd.read_excel(input_path)
    else:
        raise ValueError('Unsupported input file type. Use CSV/XLSX.')

    # Build Cleaned_data if missing
    if 'Cleaned_data' not in df.columns:
        obj_cols = [c for c in df.columns if df[c].dtype == object]
        if obj_cols:
            df['Cleaned_data'] = df[obj_cols].astype(str).agg(' '.join, axis=1)
        else:
            raise RuntimeError('No Cleaned_data and no textual columns to build it from.')

    X = embed_texts(df['Cleaned_data'], emb_tuple)
    try:
        preds = model.predict(X)
    except Exception as e:
        raise RuntimeError(f"Model does not support predict() or failed: {e}")

    out_df = df.copy()
    out_df['predicted_cluster'] = preds

    if output_path.lower().endswith('.xlsx'):
        with pd.ExcelWriter(output_path, engine='openpyxl') as w:
            out_df.to_excel(w, index=False)
    else:
        out_df.to_csv(output_path, index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description='NLP Clustering Predictor (KMeans)')
    p.add_argument('--input', required=True, help='Path to input CSV/XLSX')
    p.add_argument('--output', required=True, help='Path to output assignments CSV/XLSX')
    args = p.parse_args(argv)
    predict_file(args.input, args.output)


if __name__ == '__main__':
    sys.exit(main())
