/*
 * cosine_sim.cu — CUDA Kernel for Cosine Similarity Computation
 *
 * Computes pairwise cosine similarities between a query vector and
 * all M stored vectors in the database, in parallel.
 *
 * Launch config:
 *   blocks  = ceil(M / BLOCK_SIZE)
 *   threads = BLOCK_SIZE
 *
 * Each thread handles one stored vector i.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include "cosine_sim.cuh"

#define BLOCK_SIZE 256

/**
 * cosine_sim_kernel
 *
 * @param query    Query vector [D]
 * @param db       Stored vectors [M x D], row-major
 * @param out      Output similarities [M]
 * @param M        Number of stored vectors
 * @param D        Embedding dimension
 */
__global__ void cosine_sim_kernel(
    const float* __restrict__ query,
    const float* __restrict__ db,
    float* __restrict__ out,
    int M, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;

    float dot    = 0.0f;
    float q_norm = 0.0f;
    float d_norm = 0.0f;

    const float* vec = db + (long)i * D;

    for (int j = 0; j < D; j++) {
        float qj = query[j];
        float dj = vec[j];
        dot    += qj * dj;
        q_norm += qj * qj;
        d_norm += dj * dj;
    }

    float denom = sqrtf(q_norm) * sqrtf(d_norm) + 1e-8f;
    out[i] = dot / denom;
}

/**
 * Host-side launcher for cosine similarity.
 *
 * @param h_query  Host query vector [D]
 * @param h_db     Host DB matrix [M x D]
 * @param h_out    Host output [M]  (caller allocates)
 * @param M        Number of stored vectors
 * @param D        Embedding dimension
 */
cudaError_t launch_cosine_sim(
    const float* h_query,
    const float* h_db,
    float* h_out,
    int M, int D)
{
    float *d_query, *d_db, *d_out;
    size_t query_bytes = D * sizeof(float);
    size_t db_bytes    = (size_t)M * D * sizeof(float);
    size_t out_bytes   = M * sizeof(float);

    cudaError_t err;

    err = cudaMalloc(&d_query, query_bytes); if (err) goto fail;
    err = cudaMalloc(&d_db,    db_bytes);    if (err) goto fail;
    err = cudaMalloc(&d_out,   out_bytes);   if (err) goto fail;

    err = cudaMemcpy(d_query, h_query, query_bytes, cudaMemcpyHostToDevice);
    if (err) goto fail;
    err = cudaMemcpy(d_db, h_db, db_bytes, cudaMemcpyHostToDevice);
    if (err) goto fail;

    int blocks = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cosine_sim_kernel<<<blocks, BLOCK_SIZE>>>(d_query, d_db, d_out, M, D);

    err = cudaGetLastError(); if (err) goto fail;
    err = cudaDeviceSynchronize(); if (err) goto fail;

    err = cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost);

fail:
    cudaFree(d_query);
    cudaFree(d_db);
    cudaFree(d_out);
    return err;
}
