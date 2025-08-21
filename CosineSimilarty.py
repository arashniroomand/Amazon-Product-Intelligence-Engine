from sentence_transformers import SentenceTransformer, util
import numpy as np


model = SentenceTransformer('all-MiniLM-L6-v2')

def filter_related_data(question, sentences):
  # Load medical-optimized model

  # Generate embeddings
  question_embed = model.encode(question, convert_to_tensor=True)
  sentence_embeds = model.encode(sentences, convert_to_tensor=True)

  # Calculate cosine similarities
  cosine_scores = util.pytorch_cos_sim(question_embed, sentence_embeds)[0]

  # Filter sentences (threshold = 0.5)
  filtered_sentences_report = [] # to show the result in output
  filtered_sentences = []
  for i, score in enumerate(cosine_scores):
          if score > 0.5:
            filtered_sentences_report.append((sentences[i], float(score)))
            filtered_sentences.append(sentences[i])
            

  print("Relevant Sentences:")
  for text, score in filtered_sentences_report:
      print(f"{score:.4f}: {text}")
      
  return filtered_sentences