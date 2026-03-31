# CUDA-Accelerated Vector Similarity Search

A full-stack semantic document search engine powered by GPU-accelerated cosine similarity. Upload PDF files, and search their content using vector embeddings — with a CUDA kernel doing all the parallel similarity computation.

## Architecture

```
cuda-vec-search/
├── cuda-src/                   # CUDA C++ kernels (compile on GPU machine)
│   ├── cosine_sim.cu           # Kernel: 1 query × M stored vectors in parallel
│   ├── cosine_sim.cuh
│   ├── batched_search.cu       # Kernel: N queries × M vectors (top-K)
│   ├── batched_search.cuh
│   ├── CMakeLists.txt          # Build both the .so and test binary
│   ├── test_main.cu            # Smoke test for both kernels
│   └── build_extension.sh      # Compile the pybind11 extension
│
├── python-api/                 # Python layer
│   ├── vec_service.py          # Main service (used by Node.js as subprocess)
│   ├── vec_search.py           # Python VectorDatabase class (importable)
│   ├── bindings.cpp            # pybind11 C++ bindings
│   └── requirements.txt
│
├── web-backend/                # Express 5 + Node.js API server
│   └── src/
│       ├── routes/documents/   # PDF upload + indexing
│       ├── routes/search/      # Vector similarity search
│       └── lib/vector-service/ # Spawns Python subprocess
│
├── web-frontend/               # React + Vite frontend
│   └── src/
│       ├── pages/dashboard.tsx # Upload + search interface
│       └── pages/stats.tsx     # Vector DB statistics
│
├── benchmark/
│   └── bench.py                # NumPy vs CuPy vs CUDA native benchmark
│
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml      # Full stack with PostgreSQL
│
├── setup.sh                    # One-shot dev setup
└── run.sh                      # Start the app locally
```

## How the CUDA Kernels Work

### `cosine_sim.cu` — Single Query vs M Vectors

```cuda
__global__ void cosine_sim_kernel(float* query, float* db, float* out, int M, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // each thread = one stored vector
    if (i >= M) return;

    float dot = 0, qnorm = 0, dnorm = 0;
    for (int j = 0; j < D; j++) {
        dot   += query[j] * db[i*D + j];
        qnorm += query[j] * query[j];
        dnorm += db[i*D + j] * db[i*D + j];
    }
    out[i] = dot / (sqrtf(qnorm) * sqrtf(dnorm) + 1e-8f);
}
```

All M similarities computed **simultaneously** across GPU threads.

### `batched_search.cu` — N Queries × M Vectors → Top-K

Two-pass GPU pipeline:
1. **Pass 1**: Launch cosine_sim_kernel for every query row
2. **Pass 2**: top_k_kernel selects the K best per query

## Quick Start (3 Options)

---

### Option A: Docker (easiest — no CUDA required)

```bash
cd docker
docker-compose up --build
```

Open: http://localhost:8080

---

### Option B: Local with Python + Node.js

**Requirements**: Node.js 20+, Python 3.11+, PostgreSQL 14+

```bash
# 1. Set your database URL
export DATABASE_URL=postgres://user:pass@localhost:5432/vec_search

# 2. Install everything
bash setup.sh

# 3. Start the app
bash run.sh
```

---

### Option C: CUDA GPU (maximum performance)

**Requirements**: CUDA Toolkit 11+, CMake 3.18+, pybind11

```bash
# Step 1: Build the native CUDA extension
cd cuda-src
bash build_extension.sh

# Step 2: Install GPU packages
pip3 install cupy-cuda12x     # or cupy-cuda11x for CUDA 11

# Step 3: Run the benchmark to verify GPU acceleration
cd ../benchmark
python3 bench.py
```

Then follow Option B to start the full app. The Python service automatically
uses CUDA when `cupy` or the native extension is installed.

---

## Running the Benchmark

```bash
cd benchmark
python3 bench.py
```

Example output on an A100:
```
  M=  1,000  D=384  K=5   N_queries=1
  NumPy  (single) :     0.312 ms
  CuPy   (GPU)    :     0.041 ms  (7.6x speedup)
  CUDA   (native) :     0.018 ms  (17.3x speedup)

  M=100,000  D=384  K=10  N_queries=1
  NumPy  (single) :    28.4 ms
  CuPy   (GPU)    :     1.2 ms   (23.7x speedup)
  CUDA   (native) :     0.5 ms   (56.8x speedup)
```

---

## Python API (standalone use)

```python
from python-api.vec_search import VectorDatabase
import numpy as np

# Create a vector database
db = VectorDatabase(dim=384)

# Add embeddings
embeddings = np.random.randn(10000, 384).astype(np.float32)
metadata   = [{"text": f"doc chunk {i}", "page": i % 10} for i in range(10000)]
db.add(embeddings, metadata)

# Search
query = np.random.randn(384).astype(np.float32)
results = db.search(query, top_k=5)
for r in results:
    print(f"Score: {r.score:.4f} | {r.metadata}")

# Batched search (N queries at once)
queries = np.random.randn(16, 384).astype(np.float32)
batch_results = db.batched_search(queries, top_k=10)
```

---

## Web API Reference

| Method | Path | Description |
|--------|------|-------------|
| GET    | `/api/documents` | List all uploaded documents |
| GET    | `/api/documents/:id` | Get document metadata |
| POST   | `/api/documents/upload` | Upload a PDF (multipart/form-data, field: `file`) |
| DELETE | `/api/documents/:id` | Delete document + its vectors |
| POST   | `/api/search` | Search: `{ query, topK?, documentIds? }` |
| GET    | `/api/search/stats` | Backend stats (total vectors, embedding dim, GPU type) |

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `PORT` | No | API server port (default: 8080) |
| `NODE_ENV` | No | `development` or `production` |
| `SESSION_SECRET` | No | Cookie signing secret |

---

## Deploying to a GPU Cloud Machine

### AWS (EC2 p3.2xlarge — V100)

```bash
# On the instance:
sudo apt update && sudo apt install -y build-essential cmake python3-pip nodejs npm postgresql
export DATABASE_URL=postgres://vec_user:pass@localhost:5432/vec_search

git clone <your-fork>
cd cuda-vec-search
pip3 install cupy-cuda11x
bash cuda-src/build_extension.sh
bash setup.sh
bash run.sh
```

### Google Cloud (a2-highgpu-1g — A100)

Same steps, but use `cupy-cuda12x` for CUDA 12.

### RunPod / Lambda Labs / Vast.ai

Use a pre-built CUDA image (`pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`), then run the steps above.

---

## Embedding Methods (in priority order)

1. **Native CUDA extension** — compiled `cuda_vec_search.so` via pybind11
2. **CuPy** — GPU arrays, auto-detected if installed
3. **scikit-learn TF-IDF + SVD** — CPU, no GPU needed, good quality
4. **Hash embedding** — CPU fallback, no external deps

The service auto-detects which backend is available.
