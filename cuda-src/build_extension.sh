#!/usr/bin/env bash
# build_extension.sh — Compile the pybind11 CUDA extension
# Requires: CUDA toolkit 11+, pybind11, CMake 3.18+, Python 3.x dev headers

set -euo pipefail

echo "Building CUDA vector search extension..."

# Install pybind11 if not available
python3 -c "import pybind11" 2>/dev/null || pip3 install pybind11

mkdir -p build
cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(which python3)"

cmake --build build --parallel "$(nproc)"

# Copy extension to python-api/
EXT=$(find build -name "cuda_vec_search*.so" | head -1)
if [ -n "$EXT" ]; then
    cp "$EXT" ../python-api/
    echo "Extension built: $EXT"
    echo "Copied to ../python-api/"
else
    echo "Build failed — .so not found"
    exit 1
fi

echo ""
echo "Test it:"
echo "  python3 -c \"import cuda_vec_search; print('CUDA extension loaded!')\""
