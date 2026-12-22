from pathlib import Path
from agentic_seo_rag.document_loader import split_into_chunks

p = Path("data/google_seo_guide.md")
chunks = split_into_chunks(p.read_text(encoding="utf-8-sig"), p.name)

for i, chunk in enumerate(chunks):
    text = chunk["text"]
    if "канонич" in text.lower() or "canonical" in text.lower():
        print(f"\n--- CHUNK {i} ({len(text)} chars) ---")
        print(text)
