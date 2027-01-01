from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
# 1. Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 2. Load text chunks
input_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_chunks_v2.csv"
df = pd.read_csv(input_path)
texts = df["text"].fillna("").tolist()
# 3. Load multilingual embedding model
model_name = "paraphrase-multilingual-MiniLM-L12-v2"
print("Loading embedding model...")
model = SentenceTransformer(model_name)
# 4. Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
# 5. Save numerical vectors
output_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_embeddings_v2.npy"
np.save(output_path, embeddings)
print("\nEmbedding generation completed!")
print("Number of chunks:", len(texts))
print("Embedding shape:", embeddings.shape)
print("First embedding (first 10 values):")
print(embeddings[0][:10])
