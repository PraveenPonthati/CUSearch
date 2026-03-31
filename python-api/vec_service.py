#!/usr/bin/env python3
"""
CUDA-Accelerated Vector Similarity Search Service
Architecture: Simulates CUDA batched cosine similarity search.
When GPU (CUDA) is available via cupy, it uses it.
Falls back to numpy-accelerated CPU search otherwise.

The design mirrors the cuda-vec-search/ CUDA kernel architecture:
- cosine_sim: computes pairwise cosine similarities between query and stored vectors
- batched_search: top-K selection over the full vector DB
"""

import sys
import json
import os
import math
import hashlib
import re

# ── Math backend (CUDA-like batched cosine similarity) ────────────────────────
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

BACKEND_TYPE = "CPU (NumPy)"
HAS_CUPY = False
try:
    import cupy as cp
    BACKEND_TYPE = "GPU (CUDA via CuPy)"
    HAS_CUPY = True
except ImportError:
    pass

# ── Embedding backend ──────────────────────────────────────────────────────────
# Use scikit-learn's TF-IDF for semantic similarity when sentence-transformers not available
HAS_SKLEARN = False
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as sk_normalize
    HAS_SKLEARN = True
except ImportError:
    pass

EMBEDDING_DIM = 512

# Global TF-IDF vectorizer (stateful - fitted on seen corpus)
_tfidf_vectorizer = None
_fitted_texts = []


def get_tfidf_embedding(texts, is_query=False):
    """
    TF-IDF based semantic embedding using scikit-learn.
    Produces dense SVD-reduced vectors from TF-IDF features.
    """
    global _tfidf_vectorizer, _fitted_texts

    if not HAS_SKLEARN:
        return [_hash_embed(t) for t in texts]

    try:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.pipeline import Pipeline

        # Combine with corpus for vocabulary
        all_texts = _fitted_texts + list(texts)
        unique_texts = list(dict.fromkeys(all_texts))  # deduplicate

        vectorizer = TfidfVectorizer(
            max_features=4000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        )

        n_components = min(EMBEDDING_DIM, len(unique_texts) - 1, 4000)
        if n_components < 2:
            return [_hash_embed(t) for t in texts]

        svd = TruncatedSVD(n_components=n_components, random_state=42)

        mat = vectorizer.fit_transform(unique_texts)
        reduced = svd.fit_transform(mat)

        # Normalize to unit vectors
        from sklearn.preprocessing import normalize
        reduced = normalize(reduced, norm="l2")

        # Map back to input texts
        text_to_idx = {t: i for i, t in enumerate(unique_texts)}
        result = []
        for t in texts:
            idx = text_to_idx.get(t, 0)
            vec = reduced[idx].tolist()
            # Pad or truncate to EMBEDDING_DIM
            if len(vec) < EMBEDDING_DIM:
                vec = vec + [0.0] * (EMBEDDING_DIM - len(vec))
            else:
                vec = vec[:EMBEDDING_DIM]
            result.append(vec)
        return result
    except Exception:
        return [_hash_embed(t) for t in texts]


def _hash_embed(text):
    """
    Deterministic hash-based embedding fallback.
    Uses character n-gram hashing for a reasonable approximation.
    """
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    vec = [0.0] * EMBEDDING_DIM
    for word in words:
        # Word-level hashing
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % EMBEDDING_DIM] += 1.0
        # Bigram hashing for context
        for i in range(len(word) - 1):
            bigram = word[i : i + 2]
            h2 = int(hashlib.md5(bigram.encode()).hexdigest(), 16)
            vec[(h2 + EMBEDDING_DIM // 2) % EMBEDDING_DIM] += 0.3

    # Normalize
    if HAS_NUMPY:
        arr = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr /= norm
        return arr.tolist()
    else:
        mag = math.sqrt(sum(x * x for x in vec))
        if mag > 0:
            vec = [x / mag for x in vec]
        return vec


def embed_texts(texts, is_query=False):
    """Generate embeddings for a list of texts."""
    if HAS_SKLEARN:
        return get_tfidf_embedding(texts, is_query=is_query)
    return [_hash_embed(t) for t in texts]


def cosine_similarity_batched(query_vec, stored_vecs):
    """
    CUDA-style batched cosine similarity.
    Computes similarity between 1 query vector and N stored vectors.

    In CUDA C++ (conceptual kernel from cosine_sim.cu):
      __global__ void cosine_sim(float* query, float* db, float* out, int N, int D) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < N) {
          float dot = 0, qnorm = 0, dnorm = 0;
          for (int j = 0; j < D; j++) {
            dot   += query[j] * db[i*D + j];
            qnorm += query[j] * query[j];
            dnorm += db[i*D + j] * db[i*D + j];
          }
          out[i] = dot / (sqrtf(qnorm) * sqrtf(dnorm) + 1e-8f);
        }
      }
    """
    if not stored_vecs:
        return []

    if HAS_CUPY:
        # GPU path via CuPy (mirrors CUDA kernel execution)
        try:
            q = cp.array(query_vec, dtype=cp.float32)
            db = cp.array(stored_vecs, dtype=cp.float32)
            q_norm = cp.linalg.norm(q)
            db_norms = cp.linalg.norm(db, axis=1)
            dots = db @ q
            scores = dots / (q_norm * db_norms + 1e-8)
            return cp.asnumpy(scores).tolist()
        except Exception:
            pass

    if HAS_NUMPY:
        # NumPy vectorized (parallel across all stored vectors)
        q = np.array(query_vec, dtype=np.float32)
        db = np.array(stored_vecs, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        db_norms = np.linalg.norm(db, axis=1)
        dots = db @ q
        scores = dots / (q_norm * db_norms + 1e-8)
        return scores.tolist()

    # Pure Python fallback
    scores = []
    q_norm = math.sqrt(sum(x * x for x in query_vec))
    for vec in stored_vecs:
        dot = sum(a * b for a, b in zip(query_vec, vec))
        v_norm = math.sqrt(sum(x * x for x in vec))
        denom = q_norm * v_norm
        scores.append(dot / (denom + 1e-8) if denom > 0 else 0.0)
    return scores


def top_k_search(query_embedding, chunks, top_k):
    """
    Batched Top-K search over the vector database.
    Mirrors batched_search.cu: finds top-K matches for query across N stored vectors.
    """
    if not chunks:
        return []

    embeddings = [c["embedding"] for c in chunks]
    scores = cosine_similarity_batched(query_embedding, embeddings)

    scored = [(score, chunk["meta"]) for score, chunk in zip(scores, chunks)]
    scored.sort(key=lambda x: x[0], reverse=True)

    return [
        {"score": max(0.0, min(1.0, float(score))), "meta": meta}
        for score, meta in scored[:top_k]
    ]


# ── PDF extraction ─────────────────────────────────────────────────────────────
try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


def extract_pdf(file_path):
    """Extract and chunk text from a PDF file."""
    if not HAS_PYPDF:
        return {"chunks": [], "page_count": 0, "error": "pypdf not installed"}

    try:
        reader = pypdf.PdfReader(file_path)
        page_count = len(reader.pages)
        chunks = []
        chunk_size = 500
        overlap = 80

        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            text = re.sub(r"\s+", " ", text).strip()

            if not text:
                continue

            # Update global corpus for TF-IDF
            _fitted_texts.append(text)

            # Sliding window chunking
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end].strip()
                if len(chunk_text) > 60:
                    chunks.append({"text": chunk_text, "page": page_num})
                start += chunk_size - overlap

        return {"chunks": chunks, "page_count": page_count}
    except Exception as e:
        return {"chunks": [], "page_count": 0, "error": str(e)}


def get_stats():
    """Return backend statistics."""
    embed_method = "scikit-learn TF-IDF" if HAS_SKLEARN else "Hash Embed"
    return {
        "totalVectors": 0,
        "indexSizeBytes": 0,
        "embeddingDimension": EMBEDDING_DIM,
        "backendType": f"{BACKEND_TYPE} + {embed_method}",
    }


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No command specified"}))
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "extract":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No file path provided"}))
            sys.exit(1)
        result = extract_pdf(sys.argv[2])
        print(json.dumps(result))

    elif cmd == "embed":
        mode = sys.argv[2] if len(sys.argv) > 2 else "--single"
        stdin_data = sys.stdin.read().strip()
        if mode == "--batch":
            texts = json.loads(stdin_data)
            embeddings = embed_texts(texts)
            print(json.dumps(embeddings))
        else:
            # single text (query)
            embedding = embed_texts([stdin_data], is_query=True)[0]
            print(json.dumps(embedding))

    elif cmd == "search":
        stdin_data = sys.stdin.read().strip()
        payload = json.loads(stdin_data)
        query_embedding = payload["query_embedding"]
        chunks = payload["chunks"]
        top_k = payload.get("top_k", 5)
        results = top_k_search(query_embedding, chunks, top_k)
        print(json.dumps(results))

    elif cmd == "stats":
        print(json.dumps(get_stats()))

    else:
        print(json.dumps({"error": f"Unknown command: {cmd}"}))
        sys.exit(1)


if __name__ == "__main__":
    main()
