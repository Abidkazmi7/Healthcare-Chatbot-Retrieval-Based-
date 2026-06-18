import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

df = pd.read_csv(r"data/medquad.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Handle nulls before creating embeddings
df["answer"] = df["answer"].fillna("")

combined_text = (df["question"] + " " + df["answer"]).tolist()

print("Generating embeddings...")
embeddings = model.encode(combined_text, convert_to_numpy = True)

np.save("data/qna_embeddings.npy", embeddings)
df.to_csv("data/processed_data.csv", index=False)

print("Saved embeddings!")