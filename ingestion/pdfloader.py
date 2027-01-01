from pathlib import Path
import pandas as pd
from pypdf import PdfReader
PROJECT_ROOT = Path(__file__).resolve().parent.parent
pdf_path = PROJECT_ROOT / "data" / "raw" / "kisan.pdf"
# to Read PDF
reader = PdfReader(pdf_path)
records = []
#Extract text from every page
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    records.append({
        "document": pdf_path.name,
        "page_number": page_number,
        "text": text.strip()
    })
# Convert to DataFrame
df = pd.DataFrame(records)
# Save extracted text
output_path = PROJECT_ROOT / "data" / "processed" / "pm_kisan_extracted.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False, encoding="utf-8")
# Display results
print("PDF ingestion completed!")
print("Total pages:", len(df))
print("Pages containing text:", (df["text"].str.len() > 0).sum())
print("\nFirst page preview:\n")
print(df.iloc[0]["text"][:1000])
