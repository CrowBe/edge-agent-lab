#!/usr/bin/env bash
set -euo pipefail

# Task 1.2: Build upstream llama.cpp (b11960+ with native LFM3 support)
# Builds Vulkan + CPU AVX2 backend in engines/llama.cpp/build-vk
# Supports user-space cmake/ninja (.venv/bin) and local Vulkan headers (engines/vulkan-sdk/include)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${ROOT_DIR}/engines/llama.cpp"
BUILD_DIR="${LLAMA_DIR}/build-vk"

if [[ -d "${ROOT_DIR}/.venv/bin" ]]; then
  export PATH="${ROOT_DIR}/.venv/bin:${PATH}"
fi

if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  mkdir -p "${ROOT_DIR}/engines"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

VULKAN_CMAKE_ARGS=()
if [[ ! -f /usr/include/vulkan/vulkan.hpp && -f "${ROOT_DIR}/engines/vulkan-sdk/include/vulkan/vulkan.hpp" ]]; then
  export VULKAN_SDK="${ROOT_DIR}/engines/vulkan-sdk"
  VULKAN_CMAKE_ARGS+=(
    "-DCMAKE_PREFIX_PATH=${ROOT_DIR}/engines/vulkan-sdk"
    "-DVulkan_INCLUDE_DIR=${ROOT_DIR}/engines/vulkan-sdk/include"
    "-DVulkan_LIBRARY=/usr/lib/libvulkan.so"
    "-DVulkan_GLSLC_EXECUTABLE=$(command -v glslc)"
  )
fi

echo "==> llama.cpp commit: $(git -C "${LLAMA_DIR}" log -1 --oneline)"
echo "==> cmake: $(command -v cmake) | ninja: $(command -v ninja) | glslc: $(command -v glslc)"

cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_SERVER=ON \
  "${VULKAN_CMAKE_ARGS[@]}"

cmake --build "${BUILD_DIR}" --target llama-bench llama-server llama-cli llama-quantize -j"$(nproc)"

echo "==> Built binaries:"
ls -lh "${BUILD_DIR}/bin/"llama-{bench,server,cli,quantize}
"${BUILD_DIR}/bin/llama-bench" --list-devices
