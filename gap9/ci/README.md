# GAP9 LLVM release

To install a release and use it with the GAP9 SDK or the el SDK, see
[`pkg/README.md`](pkg/README.md) (it is also the README.md of the toolchain tarball). In short:

```sh
curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
```

## Making a release

`.github/workflows/gap9-release.yml` runs only on request, never on pull requests or merges: in
the Actions tab, "GAP9 LLVM release", "Run workflow", or

```sh
gh workflow run gap9-release.yml -R EEESlab/llvm-project --ref gap9 \
  [-f ref=<branch|tag|commit>] [-f version=0.2] [-f release=true] [-f prerelease=false]
```

| Input | Default | |
| --- | --- | --- |
| `ref` | the branch of the run | what to build |
| `version` | `gap9/ci/VERSION` | the release number; the package version is `<version>-<12-char commit>` |
| `release` | on | publish the release; off: build, test and package only (artifacts) |
| `prerelease` | off | mark it as a pre-release (`install.sh --latest` and `gap9-llvm update` skip it without `--pre`) |
| `changes_since` | the previous release | the ref the change list starts from (for the first release, e.g. `xcv_extended`) |
| `sysroot_tag` | `gap9-sysroot` | the release holding the bundled C library (below) |

It builds, runs the lit tests, packages, and, if the tests passed and `release` is on, publishes
the release `gap9-llvm-<version>-<commit12>`. Its description (`release-notes.sh`) has the
commands to install, use, update and uninstall it, and the commits since the previous
`gap9-llvm-*` release (one line each, with the full messages in a collapsed block; the first
release lists the last 30 commits unless `changes_since` is set). Its assets are:

- `gap9-llvm-<version>-<commit12>-linux-x86_64.tar.gz` and its `.sha256`: the toolchain;
- `install.sh`: the installer, stamped with that version and this repository. Run on its own, it
  installs its release; `--latest`, `--version`, `--commit`, `--tag` pick another one. It finds
  the release through the GitHub API, downloads the tarball and checks its sha256, so nothing
  has to be unpacked by hand. The installed `gap9-llvm update` runs the newest release's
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
- `sysroot.sh <gap-gcc-toolchain> <out-dir> [<tarball>]`: extracts the bundled C library (newlib
  libc/libm, libgcc, libstdc++ and their headers, `rv32imcxgap9/ilp32`) from a GAP9 GCC toolchain
  into clang's sysroot layout; with `<tarball>`, also packs it.
- `package.sh <build-dir> <out-dir>`: writes `gap9-llvm-<version>-linux-x86_64.tar.gz` (+
  `.sha256`) and the stamped `install.sh` from the build, the sysroot (`SYSROOT=<dir or
  tarball>`, or `GAP_RISCV_GCC_TOOLCHAIN=<dir>` to run `sysroot.sh`) and `pkg/`, after a smoke
  compile, a libm link and a check that two identical memory-mapped register writes stay two
  stores.
- `release-notes.sh <tag> <sha> [<previous ref>]`: the release description, through the GitHub
  compare API (no full clone needed); `REPO=EEESlab/llvm-project` to run it locally with `gh`.
- `pkg/`: `install.sh` (the installer; it carries a copy of `ui.sh`, which `package.sh` checks),
  `gap9-llvm` (`version`, `doctor`, `list`, `update`, `uninstall`), `ui.sh`, `README.md`.
- `VERSION`: the release number.

The same steps run locally (an `ubuntu:22.04` container gives the same glibc 2.35 baseline):

```sh
gap9/ci/build.sh build && gap9/ci/test.sh build dist/test && \
  GAP_RISCV_GCC_TOOLCHAIN=/usr/lib/gap_riscv_toolchain gap9/ci/package.sh build dist
bash dist/install.sh --from-file dist/gap9-llvm-*-linux-x86_64.tar.gz
```

## The sysroot in CI

The CI container has no GAP9 GCC toolchain, so the workflow downloads the bundled C library from
the release `gap9-sysroot` of this repository (its newest `gap9-sysroot-*.tar.xz` asset). Make
and upload it once, and again only when the GAP9 GCC libraries change:

```sh
gap9/ci/sysroot.sh /usr/lib/gap_riscv_toolchain /tmp/gap9-sysroot dist/gap9-sysroot-gcc7.1.1-1.tar.xz
gh release create gap9-sysroot -R EEESlab/llvm-project --title "GAP9 LLVM sysroot" \
  --notes "newlib, libgcc and libstdc++ of GAP9 GCC 7.1.1 for gap9/ci/package.sh (see gap9/ci/README.md)" \
  dist/gap9-sysroot-gcc7.1.1-1.tar.xz dist/gap9-sysroot-gcc7.1.1-1.tar.xz.sha256
```

Its tag does not start with `gap9-llvm-`, so the installer never takes it for a toolchain
release.

Tests not covered here: GVSoC runs and board tests (they need the GAP9 SDK or the el SDK).
