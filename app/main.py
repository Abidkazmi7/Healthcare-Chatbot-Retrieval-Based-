import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from model_loader import model

df = pd.read_csv(r"data/medquad.csv")

# Create embedding of user query
def query_embedding(query):
    embedding = model.encode(
        query,
        convert_to_numpy = True
    )

    return embedding.reshape(1, -1)

# Create embedding of concatenated question & answer
def qna_embedding(df, model):
    combined_text = (df["question"] + " " + df["answer"]).tolist()

    embeddings = model.encode(
        combined_text,
        convert_to_numpy = True
    )

    return embeddings

# Compare embeddings using cosine similarity
def result_retrieval(query_embed, qna_embed):
    similarity = cosine_similarity(
        query_embed,
        qna_embed
    ).flatten()

    top_3_idx = np.argsort(similarity)[::-1][:3]
    top_3_scores = similarity[top_3_idx]

    return top_3_idx, top_3_scores

if __name__ == "__main__":
    query = "Hyperextensible skin, very unstable joints, fragile tissues, chronic fatigue, slow healing wounds"

    query_embed = query_embedding(query)
    qna_embed = np.load("data/qna_embeddings.npy")
    idx, scores = result_retrieval(query_embed, qna_embed)

    print("--- RESULTS ---")
    for num, (i, s) in enumerate(zip(idx, scores), start=1):
        print(f"{num}. You are suffering from {df['focus_area'].iloc[i]}: {df['answer'].iloc[i]} (score: {s:.4f})\n-----")