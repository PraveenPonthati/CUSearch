#pragma once
#include <cuda_runtime.h>

// Parallel cosine similarity: 1 query vs M stored vectors
__global__ void cosine_sim_kernel(
    const float* __restrict__ query,
    const float* __restrict__ db,
    float* __restrict__ out,
    int M, int D);

// Host launcher
cudaError_t launch_cosine_sim(
    const float* h_query,
    const float* h_db,
    float* h_out,
    int M, int D);
