#!/usr/bin/env bash
# LocalGiant: build llama.cpp for THIS machine (CPU, plus CUDA / ROCm / Metal / Vulkan if found).
# Everything runs locally; nothing is uploaded anywhere.
#
#   ./scripts/localgiant/install.sh                 # builds into ~/llama.cpp
#   LLAMA_DIR=/opt/llama.cpp ./scripts/localgiant/install.sh
#
# Afterwards:  python -m localgiant serve /path/to/model.gguf
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LLAMA_REF="${LLAMA_REF:-master}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "[localgiant] missing: $1 (install it first)" >&2; exit 1; }; }
need git; need cmake; need c++

if [ -d "$LLAMA_DIR/.git" ]; then
    git -C "$LLAMA_DIR" fetch -q --depth 1 origin "$LLAMA_REF" && git -C "$LLAMA_DIR" checkout -q FETCH_HEAD
else
    git clone -q --depth 1 --branch "$LLAMA_REF" https://github.com/ggml-org/llama.cpp "$LLAMA_DIR" 2>/dev/null \
        || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

FLAGS=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF)
if command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then
    FLAGS+=(-DGGML_CUDA=ON); echo "[localgiant] CUDA found"
elif command -v hipcc >/dev/null 2>&1; then
    FLAGS+=(-DGGML_HIP=ON); echo "[localgiant] ROCm found"
elif [ "$(uname)" = "Darwin" ]; then
    echo "[localgiant] macOS: Metal is on by default"
elif command -v glslc >/dev/null 2>&1; then
    FLAGS+=(-DGGML_VULKAN=ON); echo "[localgiant] Vulkan found"
else
    echo "[localgiant] CPU build"
fi

cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" "${FLAGS[@]}" >/dev/null
cmake --build "$LLAMA_DIR/build" -j "$JOBS" --target llama-server llama-cli llama-bench llama-imatrix

echo
echo "[localgiant] built: $LLAMA_DIR/build/bin/llama-server"
echo "  export LLAMA_SERVER=$LLAMA_DIR/build/bin/llama-server"
echo "  python -m localgiant serve /path/to/model.gguf"
