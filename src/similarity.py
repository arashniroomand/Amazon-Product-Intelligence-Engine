import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util

def get_top_categories(question, category_ids, category_names, category_embeds, model, top_k=3):
    question_embed = model.encode(question, convert_to_tensor=True)
    # Convert category_embeds to tensor if not already
    if not hasattr(category_embeds, 'device'):
        category_embeds_tensor = torch.tensor(category_embeds)
    else:
        category_embeds_tensor = category_embeds
    cosine_scores = util.pytorch_cos_sim(question_embed, category_embeds_tensor)[0].cpu().numpy()
    category_scores = list(zip(category_ids, category_names, cosine_scores))
    category_scores_sorted = sorted(category_scores, key=lambda x: x[2], reverse=True)
    return category_scores_sorted[:top_k], category_scores_sorted