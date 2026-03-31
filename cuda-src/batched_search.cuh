#pragma once
#include <cuda_runtime.h>

// Batched top-K search: N queries vs M stored vectors
cudaError_t batched_top_k_search(
    const float* h_queries,
    const float* h_db,
    int*   h_top_indices,
    float* h_top_scores,
    int N, int M, int D, int K);
