#!/usr/bin/env bash
# Build the EL LLVM runtime libraries with the EL LLVM itself: no GCC.
#
#   el_gap/ci/runtimes.sh <build-dir> <out-dir> [<tarball>]
#
# <build-dir> is an EL LLVM build (el_gap/ci/build.sh): its clang, lld and
# llvm-ar build the libraries. <out-dir> receives the part of the toolchain
# layout they go to, where clang's bare-metal driver looks by default for
# --target=riscv32-unknown-elf (package.sh copies it into the toolchain):
#
#   lib/clang-runtimes/riscv32-unknown-elf/     the sysroot
#     include/          newlib headers, libc++ headers (include/c++/v1)
#     lib/              libc.a libm.a libg.a libnosys.a     newlib
#                       libc++.a libc++abi.a libc++experimental.a
#     NOTICE            where they come from and their licenses
#   lib/clang/<ver>/lib/riscv32-unknown-unknown-elf/libclang_rt.builtins.a
#                       the compiler runtime (compiler-rt builtins)
#   lib/clang/<ver>/lib/riscv32-unknown-unknown-elf/cv32e40p/libclang_rt.builtins.a
#                       the same, for the CV32E40P cores of el1 (CORE-V
#                       extensions): the el SDK links it by path, clang never
#                       picks it by itself
#
# They replace the libraries of the GAP9 GCC toolchain that older releases
# bundled (newlib built by GCC, libgcc, libstdc++):
# - newlib is the same source as GAP9 GCC's (newlib 2.5.0 of riscv-newlib with
#   the GAP time.h), with the same configuration: libc and libm export the
#   same symbols and the headers are the same, except for two lines (below).
# - compiler-rt builtins replace libgcc: the 64-bit integer and the double
#   and half precision routines (GAP9 has single precision in the integer
#   registers, Zfinx). GCC's unwinder (_Unwind_*) is not needed: the SDKs
#   build with -fno-exceptions.
# - libc++ and libc++abi replace libstdc++ and libsupc++, without exceptions,
#   threads, locales, wide characters or filesystem (none is available
#   on GAP9).
# All for one multilib, -march=rv32imc_xgap9 -mabi=ilp32: GAP9 (FC and
# cluster) and el1 (Ri5ky) use it. el1 with CV32E40P cores only needs the
# builtins (PulpOS has its own libc), built a second time for its ISA: the
# CV32E40P cannot run the xgap9 (PULP v2) encodings of the first ones.
#
# Environment: NEWLIB_SRC=<riscv-newlib checkout> (default: fetched from
# NEWLIB_REPO at NEWLIB_COMMIT), JOBS (default: all cores).
# With <tarball>, also writes <tarball> (.tar.xz) of <out-dir>.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
BLD=$(cd "${1:?usage: runtimes.sh <build-dir> <out-dir> [<tarball>]}" && pwd)
OUT=${2:?usage: runtimes.sh <build-dir> <out-dir> [<tarball>]}
TARBALL=${3:-}
JOBS=${JOBS:-$(nproc)}
# riscv-newlib (newlib 2.5.0 with the RISC-V port), the base of GAP9 GCC's newlib
NEWLIB_REPO=${NEWLIB_REPO:-https://github.com/riscv-collab/riscv-newlib}
NEWLIB_COMMIT=${NEWLIB_COMMIT:-ccd8a0a4ffbbc00400892334eaf64a1616302b35}

BIN=$BLD/bin
for t in clang clang++ ld.lld llvm-ar llvm-ranlib llvm-nm llvm-readelf llvm-objdump llvm-strip; do
  [ -x "$BIN/$t" ] || { echo "runtimes.sh: $BIN/$t not found: build with el_gap/ci/build.sh first" >&2; exit 1; }
done
CLANG_MAJOR=$(sed -n 's/^#define CLANG_VERSION_MAJOR \([0-9]*\).*/\1/p' "$BLD/tools/clang/include/clang/Basic/Version.inc")
TRIPLE=riscv32-unknown-elf
TARGET="--target=$TRIPLE -march=rv32imc_xgap9 -mabi=ilp32 -mno-relax"

mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf -- "$WORK"' EXIT
SR=$OUT/lib/clang-runtimes/$TRIPLE
RT=$OUT/lib/clang/$CLANG_MAJOR/lib/riscv32-unknown-unknown-elf
rm -rf "$SR" "$RT"
mkdir -p "$SR/lib" "$RT"

# compiler-rt builtins =========================================================
# The atomics (atomic.c) need a lock library: GAP9 has no A extension and the
# SDKs do not use C11 atomics.
# build_builtins <name> <flags> <dest>
build_builtins() {
  cmake -G Ninja -S "$SRC/compiler-rt/lib/builtins" -B "$WORK/$1" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=Generic -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DCMAKE_C_COMPILER="$BIN/clang" -DCMAKE_ASM_COMPILER="$BIN/clang" \
    -DCMAKE_AR="$BIN/llvm-ar" -DCMAKE_RANLIB="$BIN/llvm-ranlib" -DCMAKE_NM="$BIN/llvm-nm" \
    -DCMAKE_C_COMPILER_TARGET=$TRIPLE -DCMAKE_ASM_COMPILER_TARGET=$TRIPLE \
    -DCMAKE_C_FLAGS="$2 -ffunction-sections -fdata-sections" -DCMAKE_ASM_FLAGS="$2" \
    -DCOMPILER_RT_BAREMETAL_BUILD=ON -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON \
    -DCOMPILER_RT_BUILTINS_ENABLE_PIC=OFF -DCOMPILER_RT_EXCLUDE_ATOMIC_BUILTIN=ON \
    -DLLVM_CMAKE_DIR="$SRC/llvm/cmake/modules" > "$WORK/$1.log"
  ninja -C "$WORK/$1" -j "$JOBS" >> "$WORK/$1.log" || { tail -30 "$WORK/$1.log"; exit 1; }
  mkdir -p "$(dirname "$3")"
  cp "$WORK/$1/lib/generic/libclang_rt.builtins-riscv32.a" "$3"
}
build_builtins builtins "$TARGET" "$RT/libclang_rt.builtins.a"
# CV32E40P: the ISA of the el SDK's el1 applications (rtos/pulpos/el/build.py)
CV32E40P_TARGET="--target=$TRIPLE -march=rv32imc_zicsr_zifencei_zfinx_xcvhwlp_xcvmem_xcvmac_xcvalu_xcvsimd_xcvbi_xcvelw_xcvbitmanip -mabi=ilp32 -mcpu=cv32e40p -ffreestanding -fno-builtin"
build_builtins builtins-cv32e40p "$CV32E40P_TARGET" "$RT/cv32e40p/libclang_rt.builtins.a"
# Where clang -rtlib=compiler-rt (the bare-metal default) takes it
[ "$("$BIN/clang" $TARGET -rtlib=compiler-rt -print-libgcc-file-name)" = "$BLD/lib/clang/$CLANG_MAJOR/lib/riscv32-unknown-unknown-elf/libclang_rt.builtins.a" ] \
  || { echo "runtimes.sh: clang does not look for the builtins in lib/clang/$CLANG_MAJOR/lib/riscv32-unknown-unknown-elf" >&2; exit 1; }

# newlib =======================================================================
NL=$WORK/newlib-src
if [ -n "${NEWLIB_SRC:-}" ]; then
  cp -r "$NEWLIB_SRC" "$NL"
  rm -rf "$NL/.git"
else
  git init -q "$NL"
  git -C "$NL" fetch -q --depth 1 "$NEWLIB_REPO" "$NEWLIB_COMMIT"
  git -C "$NL" checkout -q FETCH_HEAD
  rm -rf "$NL/.git"
fi
[ -f "$NL/newlib/libc/machine/riscv/setjmp.S" ] || { echo "runtimes.sh: $NL is not riscv-newlib" >&2; exit 1; }
# The GAP headers of GAP9 GCC's newlib: clock() counts at 100 kHz, and the
# unused Old_types.h.
mkdir -p "$NL/newlib/libc/machine/riscv/machine"
cat > "$NL/newlib/libc/machine/riscv/machine/time.h" <<'EOF'
#ifndef _RISCV_MACHINE_TIME_H
#define _RISCV_MACHINE_TIME_H

#define _CLOCKS_PER_SEC_ 100000

#endif
EOF
cat > "$NL/newlib/libc/machine/riscv/machine/Old_types.h" <<'EOF'
#ifndef _RISCV_MACHINE_TYPES_H
#define _RISCV_MACHINE_TYPES_H

#include <machine/_default_types.h>

#define __machine_dev_t_defined
typedef unsigned long long __dev_t;

#define __machine_uid_t_defined
typedef unsigned int __uid_t;

#define __machine_gid_t_defined
typedef unsigned int __gid_t;
#define __machine_off_t_defined
typedef long long _off_t;

#define __machine_fpos_t_defined
typedef unsigned long long _fpos_t;

#define __machine_time_t_defined
typedef unsigned long long time_t;

#define __machine_ino_t_defined
typedef unsigned long long __ino_t;

#define __machine_nlink_t_defined
typedef unsigned int __nlink_t;

#define __machine_ssize_t_defined
typedef long signed int _ssize_t;

#endif
EOF
# __sentinel (an attribute macro no newlib header uses) is a parameter name in
# libc++: C only. With _HAVE_CC_INHIBIT_LOOP_TO_LIBCALL (newlib.h, GCC only),
# these are the two header differences with GAP9 GCC's newlib.
perl -0pi -e 's/^(#define\t__sentinel\b[^\n]*)$/#ifndef __cplusplus \/* EL LLVM: a parameter name in libc++ *\/\n$1\n#endif/mg' \
  "$NL/newlib/libc/include/sys/cdefs.h"
[ "$(grep -c 'EL LLVM: a parameter name in libc++' "$NL/newlib/libc/include/sys/cdefs.h")" = 2 ] \
  || { echo "runtimes.sh: cannot patch __sentinel in newlib's sys/cdefs.h" >&2; exit 1; }

# aligned_alloc calls posix_memalign, which newlib 2.5.0 has only in its Linux
# and RTEMS ports: an undefined symbol in every link that takes aligned_alloc,
# as libc++'s operator new does. memalign instead, as later newlib releases do.
perl -0pi -e 's/\tvoid \*p;\n\tint error;\n\n\terror = posix_memalign\(&p, alignment, size\);\n\n\treturn \(error == 0 \? p : NULL\);/\treturn memalign(alignment, size);/' \
  "$NL/newlib/libc/stdlib/aligned_alloc.c"
grep -q 'return memalign(alignment, size);' "$NL/newlib/libc/stdlib/aligned_alloc.c" \
  || { echo "runtimes.sh: cannot patch newlib's aligned_alloc.c" >&2; exit 1; }
sed -i 's/^#include <stdlib.h>$/#include <stdlib.h>\n#include <malloc.h>/' "$NL/newlib/libc/stdlib/aligned_alloc.c"

# GAP9 GCC's configuration (riscv-gnu-toolchain Makefile.in, build-newlib), -Os.
# newlib 2.5.0 is older C that clang rejects by default (implicit declarations
# and int, int/pointer conversions): warnings, as with GCC 7.
NL_WARN="-w -Wno-error=implicit-function-declaration -Wno-error=implicit-int -Wno-error=int-conversion -Wno-error=incompatible-pointer-types -Wno-error=return-type"
mkdir -p "$WORK/newlib"
(cd "$WORK/newlib" && "$NL/configure" --target=$TRIPLE --prefix="$WORK/newlib-install" --disable-multilib \
  --enable-newlib-io-long-double --enable-newlib-io-long-long --enable-newlib-io-c99-formats \
  CC_FOR_TARGET="$BIN/clang $TARGET" AS_FOR_TARGET="$BIN/clang $TARGET" \
  AR_FOR_TARGET="$BIN/llvm-ar" RANLIB_FOR_TARGET="$BIN/llvm-ranlib" NM_FOR_TARGET="$BIN/llvm-nm" \
  LD_FOR_TARGET="$BIN/ld.lld" READELF_FOR_TARGET="$BIN/llvm-readelf" \
  OBJDUMP_FOR_TARGET="$BIN/llvm-objdump" STRIP_FOR_TARGET="$BIN/llvm-strip" \
  CFLAGS_FOR_TARGET="-Os -ffunction-sections -fdata-sections $NL_WARN" \
  MAKEINFO=true > "$WORK/newlib.log" 2>&1 \
  && make -j "$JOBS" MAKEINFO=true all >> "$WORK/newlib.log" 2>&1 \
  && make MAKEINFO=true install >> "$WORK/newlib.log" 2>&1) || { tail -30 "$WORK/newlib.log"; exit 1; }
cp -r "$WORK/newlib-install/$TRIPLE/include" "$SR/"
cp "$WORK/newlib-install/$TRIPLE/lib"/{libc.a,libm.a,libg.a,libnosys.a} "$SR/lib/"

# libc++, libc++abi ============================================================
# Against the newlib above. libc++.a contains libc++abi (clang++ links
# -lc++ only). The shared targets (not built) are renamed: on a Generic system
# CMake makes them static libraries of the same name.
# charconv (LLVM libc's float parsing) includes <fenv.h> for the FE_
# macros, which newlib 2.5.0 lacks for RISC-V: a build-only stub.
mkdir -p "$WORK/cxx-inc"
printf '#pragma once\n#define FE_ALL_EXCEPT 0\n#define FE_TONEAREST 0\n' > "$WORK/cxx-inc/fenv.h"
CXX_TARGET="$TARGET -ffunction-sections -fdata-sections"
cmake -G Ninja -S "$SRC/runtimes" -B "$WORK/cxx" \
  -DCMAKE_BUILD_TYPE=MinSizeRel -DLLVM_ENABLE_RUNTIMES='libcxx;libcxxabi' \
  -DCMAKE_SYSTEM_NAME=Generic -DCMAKE_SYSTEM_PROCESSOR=riscv32 -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DCMAKE_C_COMPILER="$BIN/clang" -DCMAKE_CXX_COMPILER="$BIN/clang++" -DCMAKE_ASM_COMPILER="$BIN/clang" \
  -DCMAKE_AR="$BIN/llvm-ar" -DCMAKE_RANLIB="$BIN/llvm-ranlib" -DCMAKE_NM="$BIN/llvm-nm" \
  -DCMAKE_C_COMPILER_TARGET=$TRIPLE -DCMAKE_CXX_COMPILER_TARGET=$TRIPLE -DCMAKE_SYSROOT="$SR" \
  -DCMAKE_C_FLAGS="$CXX_TARGET" -DCMAKE_CXX_FLAGS="$CXX_TARGET -idirafter $WORK/cxx-inc" \
  -DCMAKE_INSTALL_PREFIX="$WORK/cxx-install" \
  -DLIBCXX_ENABLE_SHARED=OFF -DLIBCXX_SHARED_OUTPUT_NAME=c++-shared \
  -DLIBCXX_ENABLE_EXCEPTIONS=OFF -DLIBCXX_ENABLE_RTTI=ON -DLIBCXX_ENABLE_THREADS=OFF \
  -DLIBCXX_ENABLE_MONOTONIC_CLOCK=OFF -DLIBCXX_ENABLE_RANDOM_DEVICE=OFF -DLIBCXX_ENABLE_FILESYSTEM=OFF \
  -DLIBCXX_ENABLE_LOCALIZATION=OFF -DLIBCXX_ENABLE_WIDE_CHARACTERS=OFF -DLIBCXX_ENABLE_UNICODE=OFF \
  -DLIBCXX_ENABLE_TIME_ZONE_DATABASE=OFF -DLIBCXX_INCLUDE_BENCHMARKS=OFF -DLIBCXX_INCLUDE_TESTS=OFF \
  -DLIBCXX_CXX_ABI=libcxxabi -DLIBCXX_ENABLE_STATIC_ABI_LIBRARY=ON -DLIBCXX_USE_COMPILER_RT=ON \
  -DLIBCXXABI_ENABLE_SHARED=OFF -DLIBCXXABI_SHARED_OUTPUT_NAME=c++abi-shared \
  -DLIBCXXABI_ENABLE_EXCEPTIONS=OFF -DLIBCXXABI_ENABLE_THREADS=OFF -DLIBCXXABI_BAREMETAL=ON \
  -DLIBCXXABI_USE_LLVM_UNWINDER=OFF -DLIBCXXABI_USE_COMPILER_RT=ON -DLIBCXXABI_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_TESTS=OFF > "$WORK/cxx.log" 2>&1 || { tail -30 "$WORK/cxx.log"; exit 1; }
ninja -C "$WORK/cxx" -j "$JOBS" install >> "$WORK/cxx.log" 2>&1 || { tail -30 "$WORK/cxx.log"; exit 1; }
cp -r "$WORK/cxx-install/include/c++" "$SR/include/"
cp "$WORK/cxx-install/lib"/{libc++.a,libc++abi.a,libc++experimental.a} "$SR/lib/"

cat > "$SR/NOTICE" <<EOF
EL LLVM sysroot (multilib rv32imc_xgap9/ilp32), built with EL LLVM
(el_gap/ci/runtimes.sh).

  lib/libc.a lib/libg.a lib/libm.a lib/libnosys.a, include/ (except c++/)
      newlib 2.5.0 with the RISC-V port ($NEWLIB_REPO
      $NEWLIB_COMMIT) and the GAP machine/time.h, configured as in GAP9 GCC:
      BSD-style and other permissive licenses, see
      https://sourceware.org/newlib/COPYING.NEWLIB
      Changes from GAP9 GCC's newlib: sys/cdefs.h defines __sentinel for C
      only (a parameter name in libc++), newlib.h has no
      _HAVE_CC_INHIBIT_LOOP_TO_LIBCALL (a GCC attribute; libc is built with
      -fno-builtin), aligned_alloc calls memalign (posix_memalign is missing).
  lib/libc++.a lib/libc++abi.a lib/libc++experimental.a, include/c++/v1
      LLVM libc++ and libc++abi: Apache License v2.0 with LLVM Exceptions,
      see https://llvm.org/LICENSE.txt
  ../../clang/$CLANG_MAJOR/lib/riscv32-unknown-unknown-elf/libclang_rt.builtins.a
  ../../clang/$CLANG_MAJOR/lib/riscv32-unknown-unknown-elf/cv32e40p/libclang_rt.builtins.a
      LLVM compiler-rt builtins (GAP9 and el1 Ri5ky; el1 CV32E40P): Apache License v2.0 with LLVM Exceptions
EOF

if [ -n "$TARBALL" ]; then
  tar -C "$OUT" --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf - lib | xz -T0 -9 > "$TARBALL"
  (cd "$(dirname "$TARBALL")" && sha256sum "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256")
  echo "$TARBALL"
fi
echo "$OUT"
