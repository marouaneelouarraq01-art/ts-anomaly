"""Search the docs. Run with: python -m src.search "temperature keeps rising" """
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

DOCS = Path("docs")


def search(query, k=3):
    files = sorted(DOCS.glob("*.md"))
    texts = [f.read_text(encoding="utf-8") for f in files]
    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_vectors = model.encode(texts, normalize_embeddings=True)
    query_vector = model.encode(query, normalize_embeddings=True)
    scores = doc_vectors @ query_vector  # cosine similarity
    best = scores.argsort()[::-1][:k]
    return [(files[i].name, float(scores[i])) for i in best]


if __name__ == "__main__":
    for name, score in search(" ".join(sys.argv[1:])):
        print(f"{score:.2f}  {name}")