# GAP9 LLVM

Clang/LLVM for GAP9 and el1, built from the `gap9` branch of
[EEESlab/llvm-project](https://github.com/EEESlab/llvm-project): clang for C and C++, the clang
integrated assembler, ld.lld and the `llvm-*` binutils, with a bundled C library. It has the
PULP/GAP9 extensions (`-march=rv32imc_xgap9`) and the CORE-V ones. The GAP9 SDK selects it per
application with `-DCONFIG_TOOLCHAIN_LLVM=y` (GAP9 SDK 5.22.8 or newer: older SDKs ignore the
option without an error and build with GCC); the el SDK with `make toolchain=llvm`, for
`gap.gap9.evk` and `el.el1.evk`. The GAP9 GCC toolchain is not needed to build with it.

## Install

Each release (https://github.com/EEESlab/llvm-project/releases, tags `gap9-llvm-<version>`) has
two assets: the toolchain, `gap9-llvm-<version>-linux-x86_64.tar.gz` (+ `.sha256`), and the
installer, `install.sh`. The installer is all you download: it finds the release, downloads the
tarball, checks its sha256 and installs it.

```sh
# the newest release
curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
# or save it and choose the release
curl -fsSLO https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh
bash install.sh --version 0.2                # the newest 0.2 build
bash install.sh --commit 0123456789ab        # the build of that commit (7 to 40 hex digits)
bash install.sh --tag gap9-llvm-0.2-0123456789ab
bash install.sh --from-file gap9-llvm-0.2-0123456789ab-linux-x86_64.tar.gz   # offline
```

The `install.sh` of a release installs that release when no option is given (the `latest/`
URL above is the newest release's). It needs `curl` and `python3` (or the GitHub CLI `gh`); with
`$GITHUB_TOKEN` set it uses it for the GitHub API (rate limits, or a private fork with `--repo`).
It:

- installs into `~/.gap9-llvm/<version>` and points `~/.gap9-llvm/current` at it;
- writes `~/.gap9-llvm/env.sh`, which sets
  - `GAP_RISCV_LLVM_TOOLCHAIN=~/.gap9-llvm/current` (what both SDKs read), and
  - `PATH=$PATH:~/.gap9-llvm/current/bin` (appended, so a system `clang` keeps priority);
- adds one line to `~/.bashrc` (and `~/.zshrc` if it exists) that sources `env.sh`. Skip that
  with `--no-modify-rc` and source `env.sh` yourself.

Then it compiles a GAP9 C file and links it with the bundled libm. Other options: `--pre`
(pre-releases too), `--prefix <dir>`, `--sha256 <hex>`, `--force` (reinstall), `--quiet`,
`--yes`. Versions from other GAP9 LLVM repositories in the same prefix are kept.

Requirements: Linux x86_64 with glibc 2.35 or newer (Ubuntu 22.04, 24.04, WSL).

## Build an el SDK application with it

```sh
source <el_sdk>/sourceme.sh      # uses ~/.gap9-llvm/current when GAP_RISCV_LLVM_TOOLCHAIN is unset
make toolchain=llvm target=el.el1.evk all run     # or target=gap.gap9.evk
```

## Build a GAP9 SDK application with it

```sh
source $GAP_SDK_HOME/configs/gap9_evk_audio.sh   # your usual SDK config
cd my_app
cmake -B build-llvm -DCONFIG_TOOLCHAIN_LLVM=y
cmake --build build-llvm
cmake --build build-llvm --target run
```

`CONFIG_TOOLCHAIN_LLVM` is a Kconfig option (menu "Compiler", choice "Toolchain"), so it can also
go in the application's `sdk.config` (`CONFIG_TOOLCHAIN_LLVM=y`) or be set in `menuconfig`.
`CONFIG_TOOLCHAIN_GCC` (the default) builds with GAP9 GCC as before.

A build directory keeps the toolchain it was first configured with. To switch, use another build
directory (`build-llvm` / `build`); the SDK stops with an error instead of mixing compilers.

To use a toolchain other than `$GAP_RISCV_LLVM_TOOLCHAIN`, pass
`-DGAP_RISCV_LLVM_TOOLCHAIN=<dir>`.

## What the SDK does with it

- C/C++: `clang --target=riscv32-unknown-elf -march=rv32imc_xgap9 -mabi=ilp32 -mno-relax -mPE=8`.
  `-march=rv32imc_xgap9` predefines GAP9 GCC's macros (`__gap9__`, `__pulp__`, ...).
  `-mno-relax` is required for hardware loops.
- Warnings: the SDK adds the flags that make clang stop a `-Werror` build where GAP9 GCC 7.1.1
  does, and nowhere else (`utils/cmake/clang_flags.cmake` in the SDK). `-ffp-contract=fast` is
  the default, as in GCC.
- `.S` files are assembled by clang. `__attribute__((tiny))` is not supported by clang (warning
  `-Wunknown-attributes`): tiny data is still placed in its section but addressed with `lui`+`lw`.
- Link: `ld.lld` with `--no-check-sections` (the GAP9 linker scripts alias `.data_tiny_fc` and
  `.data_tiny_l1` on purpose).

## The bundled libraries

They are built with this toolchain (no GCC, `gap9/ci/runtimes.sh`), for `-march=rv32imc_xgap9
-mabi=ilp32` (GAP9 and el1), and installed where clang's bare-metal driver looks for
`--target=riscv32-unknown-elf`, so plain `clang` finds their headers and libraries with no `-I`,
`-L` or `--sysroot`:

- `lib/clang-runtimes/riscv32-unknown-elf/` (the sysroot):
  - `lib/libc.a`, `lib/libm.a`, `lib/libnosys.a`, `include/`: newlib, the same source and
    configuration as GAP9 GCC's (newlib 2.5.0 with the RISC-V port and the GAP `time.h`):
    libc and libm export the same functions, and the headers differ in two lines (`NOTICE`)
  - `lib/libc++.a` (with libc++abi), `include/c++/v1`: the C++ library, libc++, without
    exceptions, threads, locales or filesystem
- `lib/clang/<ver>/lib/riscv32-unknown-unknown-elf/libclang_rt.builtins.a`: the compiler
  runtime (64-bit division, double and half precision), compiler-rt; the GAP9 SDK links it in
  place of libgcc (`clang -print-libgcc-file-name` gives its path)

`NOTICE` in the sysroot gives their licenses.

## Commands

- `gap9-llvm version`: the package version, its source commit and repository, and the clang
  version.
- `gap9-llvm doctor [--run] [--keep] [-- -DCONFIG_...]`: checks glibc, the tools, the bundled
  library, `GAP_RISCV_LLVM_TOOLCHAIN` and the GAP9 SDK, then builds
  `examples/gap9/basic/helloworld` in a temp copy with `-DCONFIG_TOOLCHAIN_LLVM=y`. `--run` also
  runs it with the SDK's `run` target.
- `gap9-llvm list [--pre]`: the releases available (`*` marks this one).
- `gap9-llvm update [--latest | --version <v> | --commit <sha> | --tag <t>] [--pre] [--force]`:
  installs the newest release (or the one named) next to this one and points `current` at it,
  with the `install.sh` of the newest release. `gap9-llvm update --version <older>` goes back.
- `gap9-llvm uninstall [--yes]`: removes this repository's versions from the prefix, and
  `env.sh`, `current` and the installer's line in `~/.bashrc` / `~/.zshrc` when no other GAP9
  LLVM version is left, after asking.

## Files

`bin/`: `clang`, `clang++`, `ld.lld`, `llvm-ar`, `llvm-ranlib`, `llvm-nm`, `llvm-objdump`,
`llvm-objcopy`, `llvm-readelf`, `llvm-size`, `llvm-strip`, `llvm-addr2line`, `gap9-llvm`.
`lib/clang/*/include`: clang's own headers. `lib/clang-runtimes/riscv32-unknown-elf`: the
bundled C library. `share/gap9-llvm/`: the installer and `ui.sh`. `VERSION`: the version, the exact source commit
and the repository.
