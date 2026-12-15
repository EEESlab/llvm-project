#!/usr/bin/env bash
# Package a GAP9 LLVM build for a release.
#
#   gap9/ci/package.sh <build-dir> <out-dir>
#
# Writes to <out-dir>:
#   gap9-llvm-<version>-linux-x86_64.tar.gz (+ .sha256)   the toolchain
#   install.sh                                            the installer, stamped
#       with this version and repository: run on its own, it downloads this
#       release (or another one: --latest, --version, --commit, --tag) and
#       installs it
#
# The sysroot (newlib libc/libm, libgcc, libstdc++: see sysroot.sh) comes from
#   SYSROOT=<dir or tarball made by sysroot.sh>, or else from
#   GAP_RISCV_GCC_TOOLCHAIN=<GAP9 GCC toolchain> (sysroot.sh is run on it).
# Environment: SHA, VERSION (default <gap9/ci/VERSION>-<12-char commit>),
# REPO (default $GITHUB_REPOSITORY, else EEESlab/llvm-project).
#
# Toolchain layout:
#   bin/        clang, clang++ (link), ld.lld, llvm-ar/-ranlib/-nm/-objdump/
#               -objcopy/-readelf/-size/-strip/-addr2line, gap9-llvm
#   lib/clang/<ver>/include                    clang's own headers
#   lib/clang-runtimes/riscv32-unknown-elf/    the sysroot: clang finds its
#               headers and libraries with no -I/-L/--sysroot
#   share/gap9-llvm/   install.sh, ui.sh
#   VERSION, README.md
# Prints the tarball path on its last line.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
BLD=$1
OUTDIR=$2
SHA=${SHA:-$(git -C "$SRC" rev-parse HEAD)}
VERSION=${VERSION:-$(cat "$HERE/VERSION")-${SHA:0:12}}
REPO=${REPO:-${GITHUB_REPOSITORY:-EEESlab/llvm-project}}
NAME=gap9-llvm-$VERSION
PKG=$HERE/pkg

case $VERSION in ''|*/*|.*|*[[:space:]]*) echo "package.sh: bad VERSION '$VERSION'" >&2; exit 1;; esac

# The installer carries a copy of ui.sh (it is downloaded on its own): it must
# be the one shipped in share/gap9-llvm/.
if ! diff <(sed -n '/^# --- ui.sh begin/,/^# --- ui.sh end/p' "$PKG/install.sh" | sed '1d;$d') "$PKG/ui.sh" >/dev/null; then
  echo "package.sh: the ui.sh copy in pkg/install.sh differs from pkg/ui.sh" >&2
  exit 1
fi

mkdir -p "$OUTDIR"; OUTDIR=$(cd "$OUTDIR" && pwd)
STAGE=$(mktemp -d)
trap 'rm -rf -- "$STAGE"' EXIT
P=$STAGE/$NAME
mkdir -p "$P/bin" "$P/lib/clang" "$P/share/gap9-llvm"

# Compiler, linker and binutils.
CLANG_MAJOR=$(sed -n 's/^#define CLANG_VERSION_MAJOR \([0-9]*\).*/\1/p' "$BLD/tools/clang/include/clang/Basic/Version.inc")
cp "$BLD/bin/clang-$CLANG_MAJOR" "$P/bin/clang"
cp "$BLD/bin/lld" "$P/bin/ld.lld"
ln -s clang "$P/bin/clang++"
# llvm-ranlib/-strip/-readelf/-addr2line are links to multi-call tools in the
# build tree: -L copies the binary.
for t in llvm-ar llvm-ranlib llvm-nm llvm-objdump llvm-objcopy llvm-readelf llvm-size llvm-strip llvm-addr2line; do
  cp -L "$BLD/bin/$t" "$P/bin/$t"
done
strip --strip-all "$P/bin/clang" "$P/bin/ld.lld" "$P"/bin/llvm-*
cp -r "$BLD/lib/clang/$CLANG_MAJOR" "$P/lib/clang/"

# The sysroot, where clang's bare-metal driver looks by default.
SR=$P/lib/clang-runtimes/riscv32-unknown-elf
mkdir -p "$SR"
if [ -n "${SYSROOT:-}" ] && [ -d "$SYSROOT" ]; then
  cp -r "$SYSROOT/." "$SR/"
elif [ -n "${SYSROOT:-}" ]; then
  tar -C "$SR" -xf "$SYSROOT"
elif [ -n "${GAP_RISCV_GCC_TOOLCHAIN:-}" ]; then
  "$HERE/sysroot.sh" "$GAP_RISCV_GCC_TOOLCHAIN" "$SR"
else
  echo "package.sh: set SYSROOT (made by sysroot.sh) or GAP_RISCV_GCC_TOOLCHAIN for the C library" >&2
  exit 1
fi
for f in lib/libc.a lib/libm.a lib/libgcc.a include/math.h include/c++/7.1.1/bits/c++config.h; do
  [ -f "$SR/$f" ] || { echo "package.sh: the sysroot has no $f" >&2; exit 1; }
done

install -m 644 "$PKG/ui.sh"     "$P/share/gap9-llvm/"
install -m 644 "$PKG/README.md" "$P/README.md"
sed -e "s#^REPO_DEFAULT=.*#REPO_DEFAULT=$REPO#" "$PKG/gap9-llvm" > "$P/bin/gap9-llvm"
chmod 755 "$P/bin/gap9-llvm"

CLANG_VERSION_LINE=$("$P/bin/clang" --version | head -1)
CLANG_FULL=$(sed -n 's/.*clang version \([0-9][0-9.]*\).*/\1/p' <<<"$CLANG_VERSION_LINE")
# The installer, stamped with this release: on its own it installs this
# release; inside the package, gap9-llvm update uses the newest one's.
sed -e "s#^PKG_VERSION=.*#PKG_VERSION=$VERSION     \# this release (stamped by package.sh)#" \
    -e "s#^REPO_DEFAULT=.*#REPO_DEFAULT=$REPO#" \
    -e "s#^CLANG_VER=.*#CLANG_VER=$CLANG_FULL#" "$PKG/install.sh" > "$STAGE/install.sh"
grep -q "^PKG_VERSION=$VERSION " "$STAGE/install.sh" && grep -q "^REPO_DEFAULT=$REPO\$" "$STAGE/install.sh" \
  || { echo "package.sh: cannot stamp the installer" >&2; exit 1; }
bash -n "$STAGE/install.sh"
install -m 755 "$STAGE/install.sh" "$P/share/gap9-llvm/install.sh"
cat > "$P/VERSION" <<EOF
$VERSION
commit $SHA
repo $REPO
$CLANG_VERSION_LINE
EOF

# Smoke test: the packaged clang compiles GAP9 C and C++ (GAP9 and el1 use the
# same -march) and links with the bundled libm and libgcc through ld.lld,
# with no -I/-L/--sysroot.
GAP9=(--target=riscv32-unknown-elf -march=rv32imc_xgap9 -mabi=ilp32 -mno-relax -O2)
cat > "$STAGE/t.c" <<'EOF'
#include <math.h>
float f(float *a, int n) { float s = 0; for (int i = 0; i < n; i++) s += sqrtf(a[i]) * sinf(a[i]); return s; }
void dma_push(unsigned base, unsigned v) { __builtin_pulp_OffsetedWrite(v, (int *)base, 0); __builtin_pulp_OffsetedWrite(v, (int *)base, 0); }
EOF
"$P/bin/clang" "${GAP9[@]}" -c "$STAGE/t.c" -o "$STAGE/t.o"
"$P/bin/clang" "${GAP9[@]}" -fuse-ld=lld -nostartfiles -nostdlib -Wl,--entry=f -Wl,--gc-sections \
  "$STAGE/t.o" -lm -lc -lgcc -o "$STAGE/t.elf"
"$P/bin/llvm-nm" "$STAGE/t.elf" | grep -q ' sinf$' || { echo "package.sh: the smoke link did not take sinf from libm" >&2; exit 1; }
# Two identical memory-mapped register writes stay two stores (DMA FIFO).
[ "$("$P/bin/llvm-objdump" -d --no-show-raw-insn "$STAGE/t.o" | awk '/<dma_push>:/{on=1;next} /^$/{on=0} on && /\tsw\t/' | wc -l)" = 2 ] \
  || { echo "package.sh: dma_push does not have two stores" >&2; exit 1; }
printf '#include <vector>\nint g() { std::vector<int> v(3); return (int)v.size(); }\n' > "$STAGE/t.cpp"
"$P/bin/clang++" "${GAP9[@]}" -stdlib=libstdc++ -fno-exceptions -c "$STAGE/t.cpp" -o "$STAGE/t2.o"

# Reproducible tarball; mtimes = commit date.
MTIME=$(git -C "$SRC" show -s --format=%cI "$SHA" 2>/dev/null || date -u +%Y-%m-%dT%H:%M:%SZ)
TARBALL=$OUTDIR/$NAME-linux-x86_64.tar.gz
tar -C "$STAGE" --sort=name --owner=0 --group=0 --numeric-owner --mtime="$MTIME" \
    -cf - "$NAME" | gzip -9n > "$TARBALL.tmp"
mv "$TARBALL.tmp" "$TARBALL"
install -m 755 "$STAGE/install.sh" "$OUTDIR/install.sh"
(cd "$OUTDIR" && sha256sum "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256")
echo "$CLANG_VERSION_LINE"
echo "$OUTDIR/install.sh"
echo "$TARBALL"
