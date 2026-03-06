"""
vector_store.py
Generates embeddings using sentence-transformers and stores/retrieves
them using FAISS for fast similarity search.
"""

import os
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss

from knowledge_base import Document

# Model used for local embeddings (no API key required)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INDEX_PATH = ".cache/faiss_index.bin"
DOCS_PATH = ".cache/documents.pkl"


class VectorStore:
    """
    Manages document embeddings using FAISS.
    Uses sentence-transformers for local, free embeddings.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"🔄 Loading embedding model: {model_name} ...")
        self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatL2 | None = None
        self.documents: list[Document] = []
        self.embedding_dim: int = 384  # all-MiniLM-L6-v2 outputs 384-dim vectors

    def build_index(self, documents: list[Document]) -> None:
        """Embed all documents and build the FAISS index."""
        self.documents = documents
        texts = [f"{doc.title}\n\n{doc.content}" for doc in documents]

        print(f"⚙️  Generating embeddings for {len(texts)} chunks ...")
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        embeddings = embeddings.astype(np.float32)

        # Normalize for cosine similarity (optional but helpful)
        faiss.normalize_L2(embeddings)

        self.embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product = cosine after normalize
        self.index.add(embeddings)

        print(f"✅ FAISS index built with {self.index.ntotal} vectors (dim={self.embedding_dim})")
        self._save_cache()

    def _save_cache(self) -> None:
        """Persist the FAISS index and documents to disk."""
        os.makedirs(".cache", exist_ok=True)
        faiss.write_index(self.index, INDEX_PATH)
        with open(DOCS_PATH, "wb") as f:
            pickle.dump(self.documents, f)
        print(f"💾 Index cached to {INDEX_PATH}")

    def load_cache(self) -> bool:
        """Load a pre-built index from disk. Returns True if successful."""
        if Path(INDEX_PATH).exists() and Path(DOCS_PATH).exists():
            self.index = faiss.read_index(INDEX_PATH)
            with open(DOCS_PATH, "rb") as f:
                self.documents = pickle.load(f)
            print(f"✅ Loaded cached FAISS index ({self.index.ntotal} vectors)")
            return True
        return False

    def search(self, query: str, top_k: int = 3) -> list[tuple[Document, float]]:
        """
        Retrieve the top-k most relevant documents for a query.

        Returns:
            List of (Document, similarity_score) tuples, sorted by relevance.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() or load_cache() first.")

        query_embedding = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.documents):
                results.append((self.documents[idx], float(score)))

        return results
