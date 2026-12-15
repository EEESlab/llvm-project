# EL LLVM release

To install a release and use it with the GAP9 SDK or the el SDK, see
[`pkg/README.md`](pkg/README.md) (it is also the README.md of the toolchain tarball). In short:

```sh
curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
```

## Making a release

Releases come from the protected `el-release` branch: see [`RELEASING.md`](RELEASING.md) for the
one-time setup (branch, ruleset) and the steps. `.github/workflows/el-release.yml` runs:

- on a pull request into `el-release`: build, test and package only (artifacts of the run);
- on a push to `el-release` (a merged pull request, or a push by a bypass actor): build, test,
  package and publish the release, with `el_gap/ci/VERSION` as the release number;
- by hand, in the Actions tab ("EL LLVM release", "Run workflow"), or

```sh
gh workflow run el-release.yml -R EEESlab/llvm-project --ref gap9 \
  [-f ref=<branch|tag|commit>] [-f version=0.3] [-f release=true] [-f prerelease=false]
```

| Input | Default | |
| --- | --- | --- |
| `ref` | the branch of the run | what to build |
| `version` | `el_gap/ci/VERSION` | the release number; the package version is `<version>-<12-char commit>` |
| `release` | on | publish the release; off: build, test and package only (artifacts) |
| `prerelease` | off | mark it as a pre-release (`install.sh --latest` and `el-llvm update` skip it without `--pre`) |
| `changes_since` | the previous release | the ref the change list starts from (for the first release, e.g. `xcv_extended`) |

It builds, runs the lit tests, builds the runtime libraries with the new clang (`runtimes.sh`),
packages, and, if the tests passed and `release` is on, publishes
the release `el-llvm-<version>-<commit12>`. Its description (`release-notes.sh`) has the
commands to install, use, update and uninstall it, and the commits since the previous
`el-llvm-*` release (one line each, with the full messages in a collapsed block; the first
release lists the last 30 commits unless `changes_since` is set). Its assets are:

- `el-llvm-<version>-<commit12>-linux-x86_64.tar.gz` and its `.sha256`: the toolchain;
- `install.sh`: the installer, stamped with that version and this repository. Run on its own, it
  installs its release; `--latest`, `--version`, `--commit`, `--tag` pick another one. It finds
  the release through the GitHub API, downloads the tarball and checks its sha256, so nothing
  has to be unpacked by hand. The installed `el-llvm update` runs the newest release's
  `install.sh`.

Both are also attached to the run as artifacts for 14 days (the toolchain and `install.sh`
separately). Running it again for the same commit and version replaces the assets of that
release.

A cold build can take longer than the 6 h limit of a GitHub-hosted runner. The build step stops
at 300 minutes and the ccache is saved: "Re-run failed jobs" then continues from it (later runs
reuse the newest ccache).

## Files

- `build.sh <build-dir> [<time-limit>]`: clang + lld, RISC-V only, Release, plus the lit test
  tools. `USE_LLD=0` links with the host linker.
- `test.sh <build-dir> <out-dir>`: runs the tests in `lit-paths.txt`; fails on any failure not in
  `known-failures.txt`.
- `runtimes.sh <build-dir> <out-dir> [<tarball>]`: builds the runtime libraries with the clang of
  `<build-dir>`, for `rv32imc_xgap9/ilp32`, in the toolchain layout: newlib libc/libm (the
  source and configuration of GAP9 GCC's, fetched from riscv-newlib at a pinned commit, or
  `NEWLIB_SRC=<dir>`), the compiler-rt builtins (in place of libgcc) and libc++ with libc++abi
  (in place of libstdc++). No GCC is needed; about a minute. With `<tarball>`, also packs it.
- `package.sh <build-dir> <out-dir>`: writes `el-llvm-<version>-linux-x86_64.tar.gz` (+
  `.sha256`) and the stamped `install.sh` from the build, the runtime libraries
  (`RUNTIMES=<dir or tarball>` made by `runtimes.sh`, else it runs `runtimes.sh`) and `pkg/`,
  after a smoke compile, a link with libm and compiler-rt, a C++ link with libc++, and a check
  that two identical memory-mapped register writes stay two stores.
- `release-notes.sh <tag> <sha> [<previous ref>]`: the release description, through the GitHub
  compare API (no full clone needed); `REPO=EEESlab/llvm-project` to run it locally with `gh`.
- `pkg/`: `install.sh` (the installer; it carries a copy of `ui.sh`, which `package.sh` checks),
  `el-llvm` (`version`, `doctor`, `list`, `update`, `uninstall`), `ui.sh`, `README.md`.
- `VERSION`: the release number.
- `RELEASING.md`: the release branch, its protection and how to make a release.

The same steps run locally (an `ubuntu:22.04` container gives the same glibc 2.35 baseline):

```sh
el_gap/ci/build.sh build && el_gap/ci/test.sh build dist/test && el_gap/ci/package.sh build dist
bash dist/install.sh --from-file dist/el-llvm-*-linux-x86_64.tar.gz
```

## The runtime libraries

Releases before these scripts bundled the libraries of GAP9 GCC 7.1.1 (newlib, libgcc,
libstdc++). `runtimes.sh` builds them with EL LLVM instead, from source, in each release:

- newlib: riscv-newlib (newlib 2.5.0 with the RISC-V port) at the commit GAP9 GCC's newlib starts
  from, plus its GAP `machine/time.h` (`CLOCKS_PER_SEC` 100000), with GAP9 GCC's configure
  options. libc and libm export the same symbols as GAP9 GCC's; the headers differ in two lines
  (`__sentinel` for C only, a parameter name in libc++; no `_HAVE_CC_INHIBIT_LOOP_TO_LIBCALL`, a
  GCC attribute), and `aligned_alloc` calls `memalign` (newlib 2.5.0 has no `posix_memalign`).
- compiler-rt builtins in place of libgcc: all the libgcc routines clang code calls (GCC's
  unwinder is not needed: the SDKs build with `-fno-exceptions`). A second copy, built for
  the CORE-V ISA of the el1 CV32E40P cores, is in `cv32e40p/` next to the first one.
- libc++ and libc++abi (merged in `libc++.a`, as `clang++` links `-lc++` only) in place of
  libstdc++, without exceptions, threads, locales, wide characters or filesystem.

The GAP9 SDK (`utils/cmake/clang_flags.cmake`) and the el SDK link the builtins by path
(`clang -print-libgcc-file-name`) and take the libc++ headers; they fall back to `-lgcc` and
libstdc++ with an older release.

Tests not covered here: GVSoC runs and board tests (they need the GAP9 SDK or the el SDK).
