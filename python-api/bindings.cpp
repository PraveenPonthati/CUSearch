/*
 * bindings.cpp — pybind11 bindings for CUDA vector similarity kernels
 *
 * Exposes the CUDA cosine similarity and batched top-K search functions
 * to Python via pybind11, accepting numpy arrays as input.
 *
 * Build:
 *   nvcc -shared -fPIC \
 *        -o cuda_vec_search.so \
 *        bindings.cpp ../src/cosine_sim.cu ../src/batched_search.cu \
 *        $(python3 -m pybind11 --includes) \
 *        -I/usr/local/cuda/include \
 *        -L/usr/local/cuda/lib64 -lcuda -lcudart
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>
#include "../src/cosine_sim.cuh"
#include "../src/batched_search.cuh"

namespace py = pybind11;

/**
 * Python wrapper for cosine_sim:
 *   compute_cosine_similarity(query: np.ndarray[float32],
 *                              db: np.ndarray[float32]) -> np.ndarray[float32]
 *
 * query: shape (D,)
 * db:    shape (M, D)
 * returns: shape (M,) — similarity scores in [-1, 1]
 */
py::array_t<float> compute_cosine_similarity(
    py::array_t<float, py::array::c_style | py::array::forcecast> query,
    py::array_t<float, py::array::c_style | py::array::forcecast> db)
{
    auto q_buf = query.request();
    auto d_buf = db.request();

    if (q_buf.ndim != 1) throw std::invalid_argument("query must be 1-D");
    if (d_buf.ndim != 2) throw std::invalid_argument("db must be 2-D [M, D]");

    int D = (int)q_buf.shape[0];
    int M = (int)d_buf.shape[0];
    if (d_buf.shape[1] != D)
        throw std::invalid_argument("query dim != db dim");

    auto out = py::array_t<float>(M);
    auto o_buf = out.request();

    cudaError_t err = launch_cosine_sim(
        static_cast<const float*>(q_buf.ptr),
        static_cast<const float*>(d_buf.ptr),
        static_cast<float*>(o_buf.ptr),
        M, D);

    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));

    return out;
}

/**
 * Python wrapper for batched_top_k_search:
 *   top_k_search(queries: np.ndarray[float32],
 *                db: np.ndarray[float32],
 *                k: int) -> (indices: np.ndarray[int32], scores: np.ndarray[float32])
 *
 * queries: shape (N, D)
 * db:      shape (M, D)
 * k:       number of top results
 * returns: tuple (indices [N, K], scores [N, K])
 */
std::pair<py::array_t<int>, py::array_t<float>> top_k_search(
    py::array_t<float, py::array::c_style | py::array::forcecast> queries,
    py::array_t<float, py::array::c_style | py::array::forcecast> db,
    int k)
{
    auto q_buf = queries.request();
    auto d_buf = db.request();

    if (q_buf.ndim != 2) throw std::invalid_argument("queries must be 2-D [N, D]");
    if (d_buf.ndim != 2) throw std::invalid_argument("db must be 2-D [M, D]");

    int N = (int)q_buf.shape[0];
    int D = (int)q_buf.shape[1];
    int M = (int)d_buf.shape[0];
    if (d_buf.shape[1] != D)
        throw std::invalid_argument("queries dim != db dim");
    if (k > M) k = M;

    auto indices = py::array_t<int>({N, k});
    auto scores  = py::array_t<float>({N, k});
    auto i_buf = indices.request();
    auto s_buf = scores.request();

    cudaError_t err = batched_top_k_search(
        static_cast<const float*>(q_buf.ptr),
        static_cast<const float*>(d_buf.ptr),
        static_cast<int*>(i_buf.ptr),
        static_cast<float*>(s_buf.ptr),
        N, M, D, k);

    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));

    return {indices, scores};
}

PYBIND11_MODULE(cuda_vec_search, m) {
    m.doc() = "CUDA-accelerated vector similarity search — pybind11 bindings";

    m.def("compute_cosine_similarity", &compute_cosine_similarity,
          py::arg("query"), py::arg("db"),
          R"(
Compute cosine similarity between a query vector and all DB vectors on GPU.

Args:
    query (np.ndarray[float32, 1D]): Query vector of shape (D,)
    db    (np.ndarray[float32, 2D]): Database matrix of shape (M, D)

Returns:
    np.ndarray[float32, 1D]: Cosine similarities of shape (M,)
)");

    m.def("top_k_search", &top_k_search,
          py::arg("queries"), py::arg("db"), py::arg("k") = 5,
          R"(
Batched top-K similarity search on GPU.

Args:
    queries (np.ndarray[float32, 2D]): Query matrix of shape (N, D)
    db      (np.ndarray[float32, 2D]): Database matrix of shape (M, D)
    k       (int): Number of top results per query

Returns:
    Tuple[np.ndarray[int32, 2D], np.ndarray[float32, 2D]]:
        (indices [N, K], scores [N, K])
)");
}
