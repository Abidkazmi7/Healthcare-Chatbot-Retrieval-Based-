from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pandas as pd

from app.model_loader import model
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# Load data once at startup
df = pd.read_csv("data/medquad.csv")
df["answer"] = df["answer"].fillna("")

qna_embed = np.load("data/qna_embeddings.npy")

# Helper functions
def query_embedding(query: str):
    return model.encode(query, convert_to_numpy=True).reshape(1, -1)


def retrieve(query_embed):
    similarity = cosine_similarity(query_embed, qna_embed).flatten()

    top_3_idx = np.argsort(similarity)[::-1][:3]
    top_3_scores = similarity[top_3_idx]

    results = []
    for i, score in zip(top_3_idx, top_3_scores):
        results.append({
            "focus_area": df["focus_area"].iloc[i],
            "answer": df["answer"].iloc[i],
            "score": float(score)
        })

    return results

# Request schema
class Query(BaseModel):
    message: str

# API endpoint
@app.post("/chat")
def chat(query: Query):
    q_emb = query_embedding(query.message)
    results = retrieve(q_emb)

    # return only top-1 for simplicity in UI
    return {
        "response": results[0]["answer"],
        "focus_area": results[0]["focus_area"],
        "top_matches": results
    }