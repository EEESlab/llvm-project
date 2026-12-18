# EL LLVM

Clang/LLVM for GAP9 and el1 (Ri5ky cores), released from the `el-release` branch of
[EEESlab/llvm-project](https://github.com/EEESlab/llvm-project): clang for C and C++, the clang
integrated assembler, ld.lld and the `llvm-*` binutils, with a bundled C library. It has the
PULP/GAP9 extensions (`-march=rv32imc_xgap9`) and the CORE-V ones. The GAP9 SDK selects it per
application with `-DCONFIG_TOOLCHAIN_LLVM=y` (GAP9 SDK 5.22.8 or newer: older SDKs ignore the
option without an error and build with GCC); the el SDK with `make toolchain=llvm`, for
`gap.gap9.evk` and `el.el1.evk` (Ri5ky cores). The GAP9 GCC toolchain is not needed to build
with it.

## Install

Each release (https://github.com/EEESlab/llvm-project/releases, tags `el-llvm-<version>`) has
two assets: the toolchain, `el-llvm-<version>-linux-x86_64.tar.gz` (+ `.sha256`), and the
installer, `install.sh`. The installer is all you download: it finds the release, downloads the
tarball, checks its sha256 and installs it.

```sh
# the newest release
curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
# or save it and choose the release
curl -fsSLO https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh
bash install.sh --version 0.2                # the newest 0.2 build
bash install.sh --commit 0123456789ab        # the build of that commit (7 to 40 hex digits)
bash install.sh --tag el-llvm-0.2-0123456789ab
bash install.sh --from-file el-llvm-0.2-0123456789ab-linux-x86_64.tar.gz   # offline
```

The `install.sh` of a release installs that release when no option is given (the `latest/`
URL above is the newest release's). It needs `curl` and `python3` (or the GitHub CLI `gh`); with
`$GITHUB_TOKEN` set it uses it for the GitHub API (rate limits, or a private fork with `--repo`).
It:

- installs into `~/.el-llvm/<version>` and points `~/.el-llvm/current` at it;
- writes `~/.el-llvm/env.sh`, which sets
  - `GAP_RISCV_LLVM_TOOLCHAIN=~/.el-llvm/current` (what both SDKs read), and
  - `PATH=$PATH:~/.el-llvm/current/bin` (appended, so a system `clang` keeps priority);
- adds one line to `~/.bashrc` (and `~/.zshrc` if it exists) that sources `env.sh`. Skip that
  with `--no-modify-rc` and source `env.sh` yourself.

Then it compiles a GAP9 C file and links it with the bundled libm. Other options: `--pre`
(pre-releases too), `--prefix <dir>`, `--sha256 <hex>`, `--force` (reinstall), `--quiet`,
`--yes`. Versions from other EL LLVM repositories in the same prefix are kept.

Requirements: Linux x86_64 with glibc 2.35 or newer (Ubuntu 22.04, 24.04, WSL).

## Coming from gap9-llvm

The releases before 0.3 were named `gap9-llvm` (`~/.gap9-llvm`, the `gap9-llvm` command, tags
`gap9-llvm-*`). Their `gap9-llvm update` does not see the `el-llvm-*` releases: install this one
with the one-line installer, then remove the old one:

```sh
curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
gap9-llvm uninstall      # removes ~/.gap9-llvm and its line in ~/.bashrc
```

## Build an el SDK application with it

```sh
source <el_sdk>/sourceme.sh      # uses ~/.el-llvm/current when GAP_RISCV_LLVM_TOOLCHAIN is unset
make toolchain=llvm target=el.el1.evk all run     # or target=gap.gap9.evk
gvrun --target el.el1.evk --parameter <app>/toolchain=llvm build run   # gvrun flow
```

el1 with CV32E40P cores (`el.el1.evk:config.core=cv32e40p`) is built with this toolchain only
(`GAP_RISCV_LLVM_TOOLCHAIN`, no `toolchain=` needed). The release has a second copy of the
compiler-rt builtins for its ISA, the CORE-V extensions
(`lib/clang/<ver>/lib/riscv32-unknown-unknown-elf/cv32e40p/libclang_rt.builtins.a`), which the
el SDK links by path: the GAP9 builtins use PULP v2 encodings the CV32E40P cannot run.

## Build NNTool generated projects with it

`NNTOOL_TOOLCHAIN=llvm` (or the deploy setting `toolchain='llvm'`, pytest `--toolchain llvm`)
builds the projects NNTool generates for GAP9 (GAP9 SDK or el SDK) and el1 Ri5ky (el SDK) with
it.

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

## Limits

- `__attribute__((tiny))` is not supported (warning `unknown attribute 'tiny'`), see below.
- OpenMP: clang emits `__kmpc_*` calls, the SDKs implement the GCC runtime (GOMP); the OpenMP
  examples do not build.
- Code built with `-Werror` can stop on warnings GCC does not give (for example mbedtls with
  `-Wunused-parameter`).

## Performance

Cycles on GVSoC, against GAP9 GCC 7.1.1, on 18 benchmarks (NNTool MobileNet V1 / V2, MLPerf
Tiny, gapcruse, DSP MFCC / RFFT / DFT): 1.3% more on GAP9 and 1.5% more on the el1 Ri5ky
(geometric means). NE16 networks are within 2%, the cluster software kernels 0 to 8% slower,
the DSP kernels up to 7% faster.

## The bundled libraries

They are built with this toolchain (no GCC, `el_gap/ci/runtimes.sh`), for `-march=rv32imc_xgap9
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

- `el-llvm version`: the package version, its source commit and repository, and the clang
  version.
- `el-llvm doctor [--run] [--keep] [-- -DCONFIG_...]`: checks glibc, the tools, the bundled
  library, `GAP_RISCV_LLVM_TOOLCHAIN` and the GAP9 SDK, then builds
  `examples/gap9/basic/helloworld` in a temp copy with `-DCONFIG_TOOLCHAIN_LLVM=y`. `--run` also
  runs it with the SDK's `run` target.
- `el-llvm list [--pre]`: the releases available (`*` marks this one).
- `el-llvm update [--latest | --version <v> | --commit <sha> | --tag <t>] [--pre] [--force]`:
  installs the newest release (or the one named) next to this one and points `current` at it,
  with the `install.sh` of the newest release. `el-llvm update --version <older>` goes back.
- `el-llvm uninstall [--yes]`: removes this repository's versions from the prefix, and
  `env.sh`, `current` and the installer's line in `~/.bashrc` / `~/.zshrc` when no other GAP9
  LLVM version is left, after asking.

## Files

`bin/`: `clang`, `clang++`, `ld.lld`, `llvm-ar`, `llvm-ranlib`, `llvm-nm`, `llvm-objdump`,
`llvm-objcopy`, `llvm-readelf`, `llvm-size`, `llvm-strip`, `llvm-addr2line`, `el-llvm`.
`lib/clang/*/include`: clang's own headers. `lib/clang-runtimes/riscv32-unknown-elf`: the
bundled C library. `share/el-llvm/`: the installer and `ui.sh`. `VERSION`: the version, the exact source commit
and the repository.
