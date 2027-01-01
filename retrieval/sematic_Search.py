
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
PROJECT_ROOT = Path(__file__).resolve().parent.parent
chunks_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_chunks_v2.csv"
embeddings_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_embeddings_v2.npy"
chunks_df = pd.read_csv(chunks_path)
chunk_embeddings = np.load(embeddings_path)
model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)
#Get the user's question
query = input("\nAsk a question about PM-KISAN: ")
#Convert question into an embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)
#Calculate similarity against all chunks
similarity_scores = np.dot(
    chunk_embeddings,
    query_embedding
)
#Retrieve top 3 matching chunks
top_k = 10
top_indices = np.argsort(similarity_scores)[::-1][:top_k]
#Display results
for rank, index in enumerate(top_indices, start=1):
    row = chunks_df.iloc[index]
    print(f"\nRank: {rank}")
    print(f"Chunk ID: {row['chunk_id']}")
    print(f"Pages: {row['start_page']} - {row['end_page']}")
    print(f"Similarity: {similarity_scores[index]:.4f}")
    print(f"Text:\n{row['text']}")
