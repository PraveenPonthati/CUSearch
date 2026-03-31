/*
 * batched_search.cu — CUDA Top-K Search over Vector Database
 *
 * Given N query vectors and M stored vectors, finds the top-K most similar
 * stored vectors for each query using batched cosine similarity.
 *
 * Strategy:
 *   1. Compute all N×M cosine similarities via cosine_sim_kernel
 *   2. For each query, run parallel reduction to find top-K results
 *
 * This mirrors how FAISS (GPU) runs: compute all similarities in parallel,
 * then select top-K in a second pass.
 */

#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include "cosine_sim.cuh"
#include "batched_search.cuh"

#define BLOCK_SIZE 256

/**
 * For each query i, select top-K indices from similarity matrix.
 *
 * @param sims       Similarity matrix [N x M]
 * @param top_indices Output top-K indices per query [N x K]
 * @param top_scores  Output top-K scores  per query [N x K]
 * @param N           Number of queries
 * @param M           Number of stored vectors
 * @param K           Number of results to return
 */
__global__ void top_k_kernel(
    const float* __restrict__ sims,
    int*   __restrict__ top_indices,
    float* __restrict__ top_scores,
    int N, int M, int K)
{
    int qi = blockIdx.x;   // query index
    if (qi >= N) return;

    const float* row = sims + qi * M;

    // Each thread handles a subset of M using a local top-K heap
    // For simplicity, thread 0 does serial selection within the row
    // (production: use parallel reduction or bitonic sort)
    if (threadIdx.x == 0) {
        int*   out_idx = top_indices + qi * K;
        float* out_sc  = top_scores  + qi * K;

        // Initialize with -inf sentinels
        for (int k = 0; k < K; k++) {
            out_idx[k] = -1;
            out_sc[k]  = -1e30f;
        }

        // Linear scan — replace with parallel bitonic sort for large M
        for (int j = 0; j < M; j++) {
            float s = row[j];
            // Find minimum in current top-K
            int min_k = 0;
            float min_s = out_sc[0];
            for (int k = 1; k < K; k++) {
                if (out_sc[k] < min_s) { min_s = out_sc[k]; min_k = k; }
            }
            if (s > min_s) {
                out_sc[min_k]  = s;
                out_idx[min_k] = j;
            }
        }

        // Sort top-K descending
        for (int a = 0; a < K - 1; a++) {
            for (int b = a + 1; b < K; b++) {
                if (out_sc[b] > out_sc[a]) {
                    float ts = out_sc[a]; out_sc[a] = out_sc[b]; out_sc[b] = ts;
                    int   ti = out_idx[a]; out_idx[a] = out_idx[b]; out_idx[b] = ti;
                }
            }
        }
    }
}

/**
 * Host-side batched top-K search launcher.
 *
 * @param h_queries      Query matrix [N x D]
 * @param h_db           Database matrix [M x D]
 * @param h_top_indices  Output indices [N x K]
 * @param h_top_scores   Output scores  [N x K]
 * @param N              Number of queries
 * @param M              Number of stored vectors
 * @param D              Embedding dimension
 * @param K              Number of top results
 */
cudaError_t batched_top_k_search(
    const float* h_queries,
    const float* h_db,
    int*   h_top_indices,
    float* h_top_scores,
    int N, int M, int D, int K)
{
    float *d_queries, *d_db, *d_sims;
    int   *d_top_indices;
    float *d_top_scores;

    size_t q_bytes    = (size_t)N * D * sizeof(float);
    size_t db_bytes   = (size_t)M * D * sizeof(float);
    size_t sim_bytes  = (size_t)N * M * sizeof(float);
    size_t idx_bytes  = (size_t)N * K * sizeof(int);
    size_t sc_bytes   = (size_t)N * K * sizeof(float);

    cudaError_t err;

    err = cudaMalloc(&d_queries,     q_bytes);   if (err) goto fail;
    err = cudaMalloc(&d_db,          db_bytes);  if (err) goto fail;
    err = cudaMalloc(&d_sims,        sim_bytes); if (err) goto fail;
    err = cudaMalloc(&d_top_indices, idx_bytes); if (err) goto fail;
    err = cudaMalloc(&d_top_scores,  sc_bytes);  if (err) goto fail;

    err = cudaMemcpy(d_queries, h_queries, q_bytes,  cudaMemcpyHostToDevice);
    if (err) goto fail;
    err = cudaMemcpy(d_db, h_db, db_bytes, cudaMemcpyHostToDevice);
    if (err) goto fail;

    // Pass 1: compute all N x M similarities
    // Launch N batches of M-cosine-similarity kernels
    for (int qi = 0; qi < N; qi++) {
        int blocks = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
        cosine_sim_kernel<<<blocks, BLOCK_SIZE>>>(
            d_queries + (long)qi * D,
            d_db,
            d_sims + (long)qi * M,
            M, D);
    }
    err = cudaDeviceSynchronize(); if (err) goto fail;

    // Pass 2: top-K selection per query
    top_k_kernel<<<N, BLOCK_SIZE>>>(d_sims, d_top_indices, d_top_scores, N, M, K);
    err = cudaDeviceSynchronize(); if (err) goto fail;

    err = cudaMemcpy(h_top_indices, d_top_indices, idx_bytes, cudaMemcpyDeviceToHost);
    if (err) goto fail;
    err = cudaMemcpy(h_top_scores,  d_top_scores,  sc_bytes,  cudaMemcpyDeviceToHost);

fail:
    cudaFree(d_queries);
    cudaFree(d_db);
    cudaFree(d_sims);
    cudaFree(d_top_indices);
    cudaFree(d_top_scores);
    return err;
}
