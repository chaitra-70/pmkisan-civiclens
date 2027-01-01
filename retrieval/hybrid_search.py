
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
#Load project data
PROJECT_ROOT = Path(__file__).resolve().parent.parent
chunks_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_chunks_v2.csv"
embeddings_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_embeddings_v2.npy"
chunks = pd.read_csv(chunks_path)
embeddings = np.load(embeddings_path)
texts = chunks["text"].fillna("").astype(str).tolist()
if len(texts) != len(embeddings):
    raise ValueError("Chunks and embeddings do not match!")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
#Tokenization for BM25
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())
tokenized_chunks = [tokenize(text) for text in texts]
bm25 = BM25Okapi(tokenized_chunks)
def retrieve_context(query, top_k=3, neighbor_window=1):
    # Semantic search
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    dense_scores = np.dot(embeddings, query_embedding)
    dense_order = np.argsort(dense_scores)[::-1]
    # BM25 keyword search
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_order = np.argsort(bm25_scores)[::-1]
    # Calculate ranks
    dense_ranks = np.empty(len(texts), dtype=int)
    bm25_ranks = np.empty(len(texts), dtype=int)
    dense_ranks[dense_order] = np.arange(1, len(texts) + 1)
    bm25_ranks[bm25_order] = np.arange(1, len(texts) + 1)
    # Reciprocal Rank Fusion
    rrf_scores = (
        1 / (60 + dense_ranks)
        + 1 / (60 + bm25_ranks)
    )
    hybrid_order = np.argsort(rrf_scores)[::-1]
    # Select top relevant chunks
    top_indices = hybrid_order[:top_k]
    # Neighboring chunk expansion
    chunk_id_to_index = {
        int(chunks.iloc[i]["chunk_id"]): i
        for i in range(len(chunks))
    }
    expanded_indices = set()
    for index in top_indices:
        current_chunk_id = int(chunks.iloc[index]["chunk_id"])
        for offset in range(-neighbor_window, neighbor_window + 1):
            neighbor_id = current_chunk_id + offset
            if neighbor_id in chunk_id_to_index:
                expanded_indices.add(chunk_id_to_index[neighbor_id])
    expanded_indices = sorted(
        expanded_indices,
        key=lambda i: int(chunks.iloc[i]["chunk_id"])
    )
    # Return structured context
    results = []
    for index in expanded_indices:
        results.append({
            "chunk_id": int(chunks.iloc[index]["chunk_id"]),
            "start_page": int(chunks.iloc[index]["start_page"]),
            "end_page": int(chunks.iloc[index]["end_page"]),
            "text": texts[index]
        })
    return results
#Test retrieval independently
if __name__ == "__main__":
    query = input("\nAsk a question about PM-KISAN: ")
    results = retrieve_context(query)
    for result in results:
        print(f"\nChunk ID: {result['chunk_id']}")
        print(
            f"Pages: {result['start_page']}-"
            f"{result['end_page']}"
        )
        print("-" * 50)
        print(result["text"])
    print("\nTotal context chunks:", len(results))
