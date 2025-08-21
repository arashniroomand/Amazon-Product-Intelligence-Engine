import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from config import CATEGORY_CSV_PATH, CATEGORY_EMBEDDINGS_PATH, CATEGORY_IDS_PATH, CATEGORY_NAMES_PATH

def load_category_data():
    df = pd.read_csv(CATEGORY_CSV_PATH)
    category_names = df['category_name'].tolist()
    category_ids = df['id'].tolist()
    return category_ids, category_names

def save_embeddings(embeddings, ids, names):
    np.save(CATEGORY_EMBEDDINGS_PATH, embeddings)
    np.save(CATEGORY_IDS_PATH, np.array(ids))
    np.save(CATEGORY_NAMES_PATH, np.array(names))

def load_embeddings():
    embeddings = np.load(CATEGORY_EMBEDDINGS_PATH)
    ids = np.load(CATEGORY_IDS_PATH)
    names = np.load(CATEGORY_NAMES_PATH)
    return ids, names, embeddings

def prepare_category_embeddings(model_name='all-MiniLM-L6-v2'):
    if os.path.exists(CATEGORY_EMBEDDINGS_PATH) and os.path.exists(CATEGORY_IDS_PATH) and os.path.exists(CATEGORY_NAMES_PATH):
        ids, names, embeddings = load_embeddings()
    else:
        ids, names = load_category_data()
        model = SentenceTransformer(model_name)
        embeddings = model.encode(list(names), convert_to_numpy=True)
        save_embeddings(embeddings, ids, names)
    return ids, names, embeddings