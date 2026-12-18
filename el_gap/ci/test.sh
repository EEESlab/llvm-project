#!/usr/bin/env bash
# Run the GAP9 lit test set and fail on any failure not listed in
# known-failures.txt.
#
#   el_gap/ci/test.sh <build-dir> <out-dir>
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
BLD=$1
OUT=$2
JOBS=${JOBS:-$(nproc)}
mkdir -p "$OUT"

paths=()
while read -r p; do
  case $p in ''|'#'*) continue;; esac
  paths+=("$SRC/$p")
done < "$HERE/lit-paths.txt"

# lit exits non-zero on the known failures too: the verdict is check-lit.py's.
"$BLD/bin/llvm-lit" -q --no-progress-bar -j "$JOBS" -o "$OUT/lit.json" "${paths[@]}" || true
python3 "$HERE/check-lit.py" "$OUT/lit.json" "$HERE/known-failures.txt"
