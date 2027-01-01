from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parent.parent
input_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pm_kisan_extracted.csv"
)
df = pd.read_csv(input_path)
CHUNK_SIZE = 250
CHUNK_OVERLAP = 40
STEP_SIZE = CHUNK_SIZE - CHUNK_OVERLAP
chunks = []
for _, row in df.iterrows():
    page_number = int(row["page_number"])
    words = str(row["text"]).split()
    for start in range(0, len(words), STEP_SIZE):
        end = min(start + CHUNK_SIZE, len(words))
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append({
            "chunk_id": len(chunks),
            "document": row["document"],
            "start_page": page_number,
            "end_page": page_number,
            "text": " ".join(chunk_words),
            "word_count": len(chunk_words)
        })
        if end == len(words):
            break
chunks_df = pd.DataFrame(chunks)
output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pm_kisan_chunks_v2.csv"
)
chunks_df.to_csv(output_path, index=False, encoding="utf-8")
print("Total chunks:", len(chunks_df))
print("\nFirst 10 chunks:")
print(chunks_df[
    ["chunk_id", "start_page", "end_page", "word_count"]
].head(10).to_string(index=False))
