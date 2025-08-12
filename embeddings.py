import os
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
from transformers import AutoTokenizer, AutoModel
import torch
from torch.utils.data import DataLoader
from nltk.tokenize import word_tokenize
import random
import gensim

class TextEmbeddings:
    output_folder = None
    def __init__(self) -> None:
        self.tfidf_vector = None
        self.w2v_model = None

    def set_output_folder(self, output_folder):
        self.output_folder = output_folder

    def embeddings_tfidf(self, text, ngram=1):
        self.tfidf_vector = TfidfVectorizer(analyzer='word', ngram_range=(ngram, ngram))
        self.tfidf_vector.fit(text.astype('U'))
        pkl_file_name =f'tfidf_vectorizer_ngram{ngram}.pkl'
        output_pkl_file =os.path.join(self.output_folder,pkl_file_name)
        joblib.dump(self.tfidf_vector, output_pkl_file)
        return self.tfidf_vector.transform(text,astype('U'))

    def embeddings_tfidf_test_data(self, text):
        return self.tfidf_vector.transform(text.astype('U'))


    def embeddings_word2vec(self, text, seed=42):
        self.set_random_seed(seed)
        self.w2v_model = Word2Vec(sentences=text, vector_size=100, sg=0,hs=1,window=5, min_count=1, workers=4, seed=seed)
        pkl_file_name =f'word2vec.pkl'
        output_pkl_file =os.path.join(self.output_folder,pkl_file_name)
        joblib.dump(self.w2v_model, output_pkl_file)
        return self.vectorize(text, model=self.w2v_model)


    def embeddings_word2vec_test_data(self, text):
        return self.vectorize(text, model=self.w2v_model)

    def vectorize(self, list_of_docs, model):
        features =[]
        for tokens in list_of_docs:
            zero_vector = np.zeros(model.vector_size)
            vectors =[]
            for token in tokens:
                if token in model.wv:
                    try:
                        vectors.append(model.wv[token])
                    except:
                        continue
            if vectors:
                vectors = np.asarray(vectors)
                avg_sec = vectors.mean(axis=0)
                features.append(avg_sec)
            else:
                features.append(zero_vector)
        return features
        

    def embeddings_bert(self, text, seed=42):
        set_random_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        model = AutoModel.from_pretrained('bert-base-uncased')
        batch_size = 8

        text = text.tolist()
        dataloader = DataLoader(text, batch_size=batch_size, shuffle=False)
        embeddings = []
        for batch in dataloader:    
            inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                outputs = model(**inputs)
            embeddings_batch = outputs.last_hidden_state[:,0,:].numpy()
            embeddings.append(embeddings_batch)
        embeddings = np.array(embeddings)
        return embeddings

    def text_tokenizer(self, text):
        return word_tokenize(text)

    def set_random_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        