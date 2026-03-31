/*
 * test_main.cu — Quick smoke test for CUDA kernels
 * Build:  cmake -B build && cmake --build build
 * Run:    ./build/vec_search_test
 */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "cosine_sim.cuh"
#include "batched_search.cuh"

static void check(cudaError_t err, const char* label) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", label, cudaGetErrorString(err));
        exit(1);
    }
}

int main() {
    const int M = 10000;   // stored vectors
    const int D = 384;     // embedding dim
    const int K = 5;       // top-K
    const int N = 4;       // batch queries

    printf("Allocating %d x %d DB + %d queries...\n", M, D, N);

    float* db      = new float[(long)M * D];
    float* queries = new float[(long)N * D];
    float* sims    = new float[M];
    int*   idx     = new int[N * K];
    float* scores  = new float[N * K];

    // Random fill
    srand(42);
    for (long i = 0; i < (long)M * D; i++) db[i]      = (rand() / (float)RAND_MAX) - 0.5f;
    for (long i = 0; i < (long)N * D; i++) queries[i]  = (rand() / (float)RAND_MAX) - 0.5f;

    // Test 1: single cosine similarity
    printf("Test 1: launch_cosine_sim (1 query, M=%d)... ", M);
    check(launch_cosine_sim(queries, db, sims, M, D), "cosine_sim");
    float best = -2.f;
    int   best_i = -1;
    for (int i = 0; i < M; i++) if (sims[i] > best) { best = sims[i]; best_i = i; }
    printf("OK — best score %.4f @ index %d\n", best, best_i);

    // Test 2: batched top-K
    printf("Test 2: batched_top_k_search (N=%d, M=%d, K=%d)... ", N, M, K);
    check(batched_top_k_search(queries, db, idx, scores, N, M, D, K), "batched_search");
    for (int q = 0; q < N; q++) {
        printf("  query %d top-%d: ", q, K);
        for (int k = 0; k < K; k++) printf("[%d:%.4f] ", idx[q*K+k], scores[q*K+k]);
        printf("\n");
    }

    delete[] db; delete[] queries; delete[] sims; delete[] idx; delete[] scores;
    printf("All tests passed.\n");
    return 0;
}
