#!/usr/bin/env bash
# Build the GAP9 LLVM sysroot (C library, math library, compiler runtime and
# C++ library) from a GAP9 GCC toolchain.
#
#   gap9/ci/sysroot.sh <gap-gcc-toolchain> <out-dir> [<tarball>]
#
# <out-dir> receives the layout clang's bare-metal driver uses by default for
# --target=riscv32-unknown-elf, so that it is a drop-in for
# <package>/lib/clang-runtimes/riscv32-unknown-elf:
#
#   include/            newlib headers, libstdc++ headers (include/c++/7.1.1)
#   lib/                libc.a libm.a libg.a libnosys.a libgcc.a
#                       libstdc++.a libsupc++.a  (rv32imcxgap9/ilp32 multilib)
#   NOTICE              where they come from and their licenses
#
# The libraries are the GAP9 GCC 7.1.1 builds, unchanged: an application built
# with GAP9 LLVM links exactly the libc/libm/libgcc a GCC build links. The
# fork's ld.lld handles their PULP relocations (R_RISCV_REL12/RELU5).
#
# With <tarball>, also writes <tarball> (.tar.xz) of <out-dir>, for CI
# (package.sh SYSROOT=<tarball>).
set -euo pipefail
TC=${1:?usage: sysroot.sh <gap-gcc-toolchain> <out-dir> [<tarball>]}
OUT=${2:?usage: sysroot.sh <gap-gcc-toolchain> <out-dir> [<tarball>]}
TARBALL=${3:-}
ML=rv32imcxgap9/ilp32
GCC_VER=7.1.1

NEWLIB_LIB=$TC/riscv32-unknown-elf/lib/$ML
GCC_LIB=$TC/lib/gcc/riscv32-unknown-elf/$GCC_VER/$ML
INC=$TC/riscv32-unknown-elf/include
CXX_INC=$INC/c++/$GCC_VER
for f in "$NEWLIB_LIB/libc.a" "$NEWLIB_LIB/libm.a" "$GCC_LIB/libgcc.a" "$CXX_INC/riscv32-unknown-elf/$ML/bits/c++config.h"; do
  [ -f "$f" ] || { echo "sysroot.sh: $f not found: $TC is not a GAP9 GCC $GCC_VER toolchain" >&2; exit 1; }
done

rm -rf "$OUT"
mkdir -p "$OUT/lib"
cp "$NEWLIB_LIB"/{libc.a,libm.a,libg.a,libnosys.a,libstdc++.a,libsupc++.a} "$OUT/lib/"
cp "$GCC_LIB/libgcc.a" "$OUT/lib/"

# Headers. libstdc++ keeps its target headers (bits/c++config.h, ...) in a
# per-multilib directory GCC selects by -march; clang looks only in
# include/c++/<ver>, so the GAP9 ones are merged there (no file names clash)
# and the other multilibs (GAP8, GAP10) are left out.
cp -r "$INC" "$OUT/include"
rm -rf "$OUT/include/c++/$GCC_VER/riscv32-unknown-elf"
(cd "$CXX_INC/riscv32-unknown-elf/$ML" && find . -type f) | while read -r f; do
  if [ -e "$OUT/include/c++/$GCC_VER/$f" ]; then echo "sysroot.sh: $f clashes with a generic libstdc++ header" >&2; exit 1; fi
done
cp -r "$CXX_INC/riscv32-unknown-elf/$ML/." "$OUT/include/c++/$GCC_VER/"

GCC_ID=$("$TC/bin/riscv32-unknown-elf-gcc" --version 2>/dev/null | head -1 || echo "GAP9 GCC $GCC_VER")
cat > "$OUT/NOTICE" <<EOF
GAP9 LLVM sysroot: libraries and headers of the GAP9 GCC toolchain
($GCC_ID), multilib $ML, unchanged.

  lib/libc.a lib/libg.a lib/libm.a lib/libnosys.a, include/ (except c++/)
      newlib and libgloss: BSD-style and other permissive licenses, see
      https://sourceware.org/newlib/COPYING.NEWLIB
  lib/libgcc.a lib/libstdc++.a lib/libsupc++.a, include/c++/
      GCC runtime libraries: GPL version 3 with the GCC Runtime Library
      Exception version 3.1, see https://www.gnu.org/licenses/gcc-exception-3.1.html
EOF

if [ -n "$TARBALL" ]; then
  tar -C "$OUT" --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf - . | xz -T0 -9 > "$TARBALL"
  (cd "$(dirname "$TARBALL")" && sha256sum "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256")
  echo "$TARBALL"
fi
