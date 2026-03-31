"""
bench.py — NumPy vs CUDA performance comparison benchmark

Benchmarks cosine similarity search with varying N (stored vectors)
and D (embedding dimensions) to demonstrate GPU speedup.

Run:
    python3 bench.py

Results show:
- Wall time for NumPy CPU vectorized search
- Wall time for CUDA GPU search (if available)
- Speedup ratio
"""

import time
import numpy as np

try:
    import cuda_vec_search as _cuda
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

CONFIGS = [
    {"M": 1_000,    "D": 384,  "K": 5,  "N_queries": 1},
    {"M": 10_000,   "D": 384,  "K": 10, "N_queries": 1},
    {"M": 100_000,  "D": 384,  "K": 10, "N_queries": 1},
    {"M": 500_000,  "D": 512,  "K": 20, "N_queries": 1},
    {"M": 100_000,  "D": 384,  "K": 10, "N_queries": 16},
]

REPEATS = 5


def bench_numpy_single(query, db, k):
    """NumPy vectorized cosine similarity (CPU)."""
    scores = db @ query
    top_k_idx = np.argpartition(scores, -k)[-k:]
    return top_k_idx[np.argsort(scores[top_k_idx])[::-1]]


def bench_numpy_batch(queries, db, k):
    """NumPy vectorized batched cosine similarity."""
    scores = queries @ db.T
    return np.argsort(scores, axis=1)[:, ::-1][:, :k]


def bench_cupy_single(query, db, k):
    """CuPy GPU cosine similarity."""
    q = cp.asarray(query)
    d = cp.asarray(db)
    scores = d @ q
    top_k_idx = cp.argpartition(scores, -k)[-k:]
    top_sorted = top_k_idx[cp.argsort(scores[top_k_idx])[::-1]]
    cp.cuda.stream.get_current_stream().synchronize()
    return top_sorted


def time_fn(fn, *args, repeats=REPEATS):
    # Warmup
    fn(*args)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return min(times) * 1000  # ms


def run_benchmarks():
    print("=" * 70)
    print(f"  CUDA Vector Similarity Search — Benchmark")
    print(f"  CUDA native: {'YES' if HAS_CUDA else 'NO'}")
    print(f"  CuPy:        {'YES' if HAS_CUPY else 'NO'}")
    print(f"  NumPy:       YES")
    print("=" * 70)

    for cfg in CONFIGS:
        M = cfg["M"]
        D = cfg["D"]
        K = cfg["K"]
        N = cfg["N_queries"]
        label = f"M={M:>7,}  D={D}  K={K}  N_queries={N}"
        print(f"\n  {label}")
        print("  " + "-" * 56)

        # Generate random normalized vectors
        rng = np.random.default_rng(42)
        db = rng.standard_normal((M, D)).astype(np.float32)
        db /= np.linalg.norm(db, axis=1, keepdims=True)

        queries = rng.standard_normal((N, D)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)

        query = queries[0]

        # NumPy single query
        if N == 1:
            t_np = time_fn(bench_numpy_single, query, db, K)
            print(f"  NumPy  (single) :  {t_np:8.3f} ms")
        else:
            t_np = time_fn(bench_numpy_batch, queries, db, K)
            print(f"  NumPy  (batch)  :  {t_np:8.3f} ms")

        # CuPy GPU (if available)
        if HAS_CUPY and N == 1:
            try:
                t_cp = time_fn(bench_cupy_single, query, db, K)
                speedup = t_np / t_cp if t_cp > 0 else float("inf")
                print(f"  CuPy   (GPU)    :  {t_cp:8.3f} ms  ({speedup:.1f}x speedup)")
            except Exception as e:
                print(f"  CuPy   (GPU)    :  ERROR: {e}")

        # CUDA native extension (if compiled)
        if HAS_CUDA and N == 1:
            try:
                t_cuda = time_fn(_cuda.compute_cosine_similarity, query, db)
                speedup = t_np / t_cuda if t_cuda > 0 else float("inf")
                print(f"  CUDA   (native) :  {t_cuda:8.3f} ms  ({speedup:.1f}x speedup)")
            except Exception as e:
                print(f"  CUDA   (native) :  ERROR: {e}")

    print("\n" + "=" * 70)
    print("  Benchmark complete.")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmarks()
