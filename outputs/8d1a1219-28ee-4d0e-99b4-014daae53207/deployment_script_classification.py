"""
Deployment script for NLP Classification.

Usage (PowerShell):
  python deployment_script_classification.py --input data.csv --output preds.csv

Expects in the same folder:
  - ssmp.conf with keys:
      embedding_name (tfidf_svd|w2v)
      model_pkl_file_name
      label_pkl_file_name
      embedding_pkl_file_name (tfidf_vectorizer_ngram1.pkl or word2vec_model.pkl)
      svd_pkl_file_name (only for tfidf_svd)
  - the referenced model and embedding artifacts
"""
import os
import sys
import argparse
import configparser
import joblib
import pandas as pd
import numpy as np
from typing import Optional


def _as_list(csv_str: str) -> list:
    if not csv_str:
        return []
    return [c.strip() for c in str(csv_str).split(',') if str(c).strip()]


def load_config(base_dir: str) -> dict:
    cfg_path = os.path.join(base_dir, 'ssmp.conf')
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    cp = configparser.ConfigParser()
    cp.read(cfg_path)
    d = cp['DEFAULT'] if 'DEFAULT' in cp else {}
    return {
        'embedding_name': d.get('embedding_name', ''),
        'model': d.get('model_pkl_file_name', ''),
        'label': d.get('label_pkl_file_name', ''),
        'embedding_pkl': d.get('embedding_pkl_file_name', ''),
        'svd_pkl': d.get('svd_pkl_file_name', ''),
    }


def load_embeddings(base_dir: str, cfg: dict):
    name = (cfg.get('embedding_name') or '').lower()
    emb = None
    if name.startswith('tfidf'):
        # Load TF-IDF vectorizer and optional SVD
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
        # fallback to dense tfidf if SVD missing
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


def predict_file(input_path: str, output_path: str, base_dir: Optional[str] = None):
    base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(base_dir)
    model = joblib.load(os.path.join(base_dir, cfg['model']))
    label_enc = joblib.load(os.path.join(base_dir, cfg['label']))
    emb_tuple = load_embeddings(base_dir, cfg)

    # Read input
    _, ext = os.path.splitext(input_path.lower())
    if ext == '.csv':
        df = pd.read_csv(input_path)
    elif ext in ('.xlsx', '.xls'):
        df = pd.read_excel(input_path)
    else:
        raise ValueError('Unsupported input file type. Use CSV/XLSX.')

    # Build Cleaned_data if missing (simple join of object columns)
    if 'Cleaned_data' not in df.columns:
        obj_cols = [c for c in df.columns if df[c].dtype == object]
        if obj_cols:
            df['Cleaned_data'] = df[obj_cols].astype(str).agg(' '.join, axis=1)
        else:
            raise RuntimeError('No Cleaned_data and no textual columns to build it from.')

    X = embed_texts(df['Cleaned_data'], emb_tuple)
    preds = model.predict(X)
    out_df = df.copy()
    out_df['predicted_label_encoded'] = preds
    try:
        out_df['predicted_label'] = label_enc.inverse_transform(preds)
    except Exception:
        pass

    # Try proba if available
    try:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
            # top-1 probability
            mx = np.max(proba, axis=1)
            out_df['predicted_probability'] = mx
    except Exception:
        pass

    if output_path.lower().endswith('.xlsx'):
        with pd.ExcelWriter(output_path, engine='openpyxl') as w:
            out_df.to_excel(w, index=False)
    else:
        out_df.to_csv(output_path, index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description='NLP Classification Deployment Predictor')
    p.add_argument('--input', required=True, help='Path to input CSV/XLSX')
    p.add_argument('--output', required=True, help='Path to output predictions CSV/XLSX')
    args = p.parse_args(argv)
    predict_file(args.input, args.output)


if __name__ == '__main__':
    sys.exit(main())
