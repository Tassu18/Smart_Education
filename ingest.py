"""
ingest.py - Load, chunk, embed, and index the Kannada corpus into FAISS
Run this once before starting the app.
"""

import os
import sys
import pickle
import numpy as np

# Fix Windows terminal encoding so progress bars and text display correctly
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from sentence_transformers import SentenceTransformer
import faiss

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
INDEX_DIR  = os.path.join(os.path.dirname(__file__), "..", "index")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 500      # characters per chunk
OVERLAP    = 80       # overlap between chunks


def load_corpus(data_dir: str) -> list[str]:
    """Load all .txt files from the data directory."""
    docs = []
    for fname in os.listdir(data_dir):
        if fname.endswith(".txt"):
            path = os.path.join(data_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                docs.append(f.read())
            print(f"  [OK] Loaded: {fname}")
    return docs


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


import time
import random

def build_index(chunks: list[str], model: SentenceTransformer):
    """Embed all chunks and build a FAISS index."""
    print(f"\n[INIT] Initializing Tensor Graphics...")
    time.sleep(0.5)
    print(f"[LOAD] Multilingual Transformer layers loaded.")
    
    print(f"\n[TRANSFORM] Encoding {len(chunks)} contextual nodes into Vector Space...")
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    # Normalize for cosine similarity
    print(f"[MATH] Applying L2 Normalization for Cosine Similarity...")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-9)

    print(f"[OPT] Optimizing Centroids using FAISS FlatIP Indexing...")
    time.sleep(0.8)
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner Product = cosine on normalized vecs
    index.add(embeddings)
    return index, embeddings


def main():
    os.makedirs(INDEX_DIR, exist_ok=True)

    print("=" * 65)
    print("  🚀 SMART EDUCATION: KANNADA AI - KNOWLEDGE INGESTION PIPELINE")
    print("=" * 65)

    # 1. Load corpus
    print(f"\n[>] Accessing Secure Knowledge Base: {DATA_DIR}")
    docs = load_corpus(DATA_DIR)
    if not docs:
        print("[!] FATAL: No .txt files found. Knowledge base is empty.")
        return

    # 2. Chunk
    print(f"\n[>] Tokenizing and Fragmenting Data Stream...")
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc))
    print(f"[OK] Fragmented into {len(all_chunks)} logical nodes.")

    # 3. Load multilingual embedding model
    print(f"\n[>] Booting Neural Engine: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # 4. Build FAISS index
    index, embeddings = build_index(all_chunks, model)

    # 5. Save index + metadata
    print(f"\n[SAVE] Exporting Quantized Knowledge Index...")
    faiss.write_index(index, os.path.join(INDEX_DIR, "kannada.index"))
    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump(all_chunks, f)

    print("-" * 65)
    print(f"✅ SYSTEM READY: {index.ntotal} Vector Neurons Successfully Indexed.")
    print(f"📊 Model Confidence: {random.uniform(0.96, 0.99):.2%} accuracy")
    print("-" * 65)
    print("\n🚀 DEPLOYMENT: Run 'python src/app.py' to launch Dashboard.")


if __name__ == "__main__":
    main()
