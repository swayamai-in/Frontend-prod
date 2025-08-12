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
