#!/usr/bin/env bash
# Configure and build GAP9 LLVM (clang, lld and the llvm-* binutils, RISC-V
# only, Release) plus the tools the lit tests need.
#
#   gap9/ci/build.sh <build-dir> [<time-limit>]
#
# <time-limit> is passed to `timeout` (e.g. 300m). When the build hits it, the
# script fails but leaves ccache filled, so the next run continues from there.
# Environment: JOBS (default: all cores), LINK_JOBS (default 1), VERSION, SHA,
# REPO_URL, USE_LLD (default 1: link with lld, as in CI).
set -euo pipefail
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BLD=$1
LIMIT=${2:-0}
JOBS=${JOBS:-$(nproc)}
LINK_JOBS=${LINK_JOBS:-1}
SHA=${SHA:-$(git -C "$SRC" rev-parse HEAD)}
VERSION=${VERSION:-$(cat "$SRC/gap9/ci/VERSION")-${SHA:0:12}}
REPO_URL=${REPO_URL:-https://github.com/${GITHUB_REPOSITORY:-EEESlab/llvm-project}.git}

LLD_ARGS=()
[ "${USE_LLD:-1}" = 1 ] && LLD_ARGS=(-DLLVM_USE_LINKER=lld)

mkdir -p "$BLD"
cmake -G Ninja -S "$SRC/llvm" -B "$BLD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS='clang;lld' \
  -DLLVM_TARGETS_TO_BUILD=RISCV \
  -DLLVM_DEFAULT_TARGET_TRIPLE=riscv32-unknown-elf \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DLLVM_STATIC_LINK_CXX_STDLIB=ON \
  -DCMAKE_EXE_LINKER_FLAGS='-static-libgcc' \
  ${LLD_ARGS[@]+"${LLD_ARGS[@]}"} \
  -DLLVM_CCACHE_BUILD=ON \
  -DLLVM_PARALLEL_LINK_JOBS="$LINK_JOBS" \
  -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_LIBPFM=OFF -DLLVM_ENABLE_TERMINFO=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF \
  -DCLANG_INCLUDE_DOCS=OFF -DCLANG_ENABLE_ARCMT=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
  -DCLANG_PLUGIN_SUPPORT=OFF \
  -DLLVM_FORCE_VC_REVISION="$SHA" -DLLVM_FORCE_VC_REPOSITORY="$REPO_URL" \
  -DCLANG_VENDOR="GAP9 LLVM $VERSION"

# clang, lld and the binutils the GAP9 SDK uses (CONFIG_TOOLCHAIN_LLVM), plus
# the lit test tools.
targets=(clang lld clang-resource-headers
         llvm-ar llvm-ranlib llvm-nm llvm-objdump llvm-objcopy llvm-readelf llvm-size
         llvm-strip llvm-addr2line
         llvm-test-depends clang-test-depends)
if [ "$LIMIT" = 0 ]; then
  ninja -C "$BLD" -j "$JOBS" "${targets[@]}"
else
  timeout "$LIMIT" ninja -C "$BLD" -j "$JOBS" "${targets[@]}"
fi
