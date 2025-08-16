import os
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import word_tokenize
import random


class TextEmbeddings:
    output_folder = None

    def __init__(self) -> None:
        self.tfidf_vector = None
        self.w2v_model = None

    def set_output_folder(self, output_folder):
        self.output_folder = output_folder
        if self.output_folder and not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def embeddings_tfidf(self, text, ngram=1):
        """Fit TF-IDF on text and return dense numpy array."""
        self.tfidf_vector = TfidfVectorizer(analyzer='word', ngram_range=(ngram, ngram))
        arr = text.astype('U') if hasattr(text, 'astype') else np.array(text, dtype='U')
        self.tfidf_vector.fit(arr)
        pkl_file_name = f'tfidf_vectorizer_ngram{ngram}.pkl'
        output_pkl_file = os.path.join(self.output_folder or '.', pkl_file_name)
        joblib.dump(self.tfidf_vector, output_pkl_file)
        transformed = self.tfidf_vector.transform(arr)
        return transformed.toarray()

    def embeddings_tfidf_test_data(self, text):
        arr = text.astype('U') if hasattr(text, 'astype') else np.array(text, dtype='U')
        return self.tfidf_vector.transform(arr).toarray()

    def embeddings_word2vec(self, text, seed=42):
        self.set_random_seed(seed)
        # local import to avoid heavy dependency at module import
        try:
            from gensim.models import Word2Vec
        except Exception as e:
            raise RuntimeError("gensim is required for Word2Vec embeddings") from e

        # Expecting `text` to be an iterable of token lists
        self.w2v_model = Word2Vec(sentences=text, vector_size=100, sg=0, hs=1, window=5, min_count=1, workers=4, seed=seed)
        pkl_file_name = f'word2vec_model.pkl'
        output_pkl_file = os.path.join(self.output_folder or '.', pkl_file_name)
        joblib.dump(self.w2v_model, output_pkl_file)
        return np.asarray(self.vectorize(text, model=self.w2v_model))

    def embeddings_word2vec_test_data(self, text):
        if self.w2v_model is None:
            raise RuntimeError("Word2Vec model is not initialized. Call embeddings_word2vec first.")
        return np.asarray(self.vectorize(text, model=self.w2v_model))

    def vectorize(self, list_of_docs, model):
        features = []
        for tokens in list_of_docs:
            zero_vector = np.zeros(model.vector_size)
            vectors = []
            for token in tokens:
                if token in model.wv:
                    try:
                        vectors.append(model.wv[token])
                    except Exception:
                        continue
            if vectors:
                vectors = np.asarray(vectors)
                avg_sec = vectors.mean(axis=0)
                features.append(avg_sec)
            else:
                features.append(zero_vector)
        return features

    def embeddings_bert(self, text, seed=42):
        self.set_random_seed(seed)
        # local imports to avoid heavy dependency at module import
        from transformers import AutoTokenizer, AutoModel
        import torch
        from torch.utils.data import DataLoader
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        model = AutoModel.from_pretrained('bert-base-uncased')
        model.eval()
        batch_size = 8

        text_list = text.tolist() if hasattr(text, 'tolist') else list(text)
        dataloader = DataLoader(text_list, batch_size=batch_size, shuffle=False)
        embeddings = []
        for batch in dataloader:
            inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                outputs = model(**inputs)
            emb_batch = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(emb_batch)
        embeddings = np.vstack(embeddings) if embeddings else np.zeros((0, model.config.hidden_size))
        return embeddings

    def text_tokenizer(self, text):
        return word_tokenize(text)

    def set_random_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        except Exception:
            pass
        