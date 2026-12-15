#!/usr/bin/env bash
# Install GAP9 LLVM: clang, ld.lld, the llvm-* binutils and the bundled runtime
# libraries (newlib libc/libm, compiler-rt builtins, libc++) for GAP9 and el1.
#
# This script is a release asset on its own: download it and run it, it
# downloads the toolchain tarball of the release it comes from and installs it.
#
#   curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
#   bash install.sh [options]
#
# Which release (default: the one this script comes with, else the latest):
#   --latest             the newest release (with --pre: pre-releases too)
#   --version <ver>      a version: 0.2 (the newest 0.2 build) or 0.2-<commit12>
#   --commit <sha>       the release built from that commit (7 to 40 hex digits)
#   --tag <tag>          a release tag, e.g. gap9-llvm-0.2-0123456789ab
#   --from-file <tar.gz> a tarball you already have (offline); checked against
#                        <tar.gz>.sha256 if present, or --sha256
# Other options:
#   --pre                let --latest / --version pick pre-releases
#   --sha256 <hex>       expected sha256 of the tarball
#   --prefix <dir>       install root (default ~/.gap9-llvm)
#   --repo <owner/name>  GitHub repository (default the one this script is from)
#   --no-modify-rc       do not add the env.sh line to ~/.bashrc / ~/.zshrc
#   --force              reinstall a version that is already installed
#   --quiet, -q          print one line (the result, or the error)
#   --yes, -y            ask nothing (no "run gap9-llvm doctor now?")
#
# Layout: <prefix>/<version>/ (the package), <prefix>/current -> <version>,
# <prefix>/env.sh, which sets
#   GAP_RISCV_LLVM_TOOLCHAIN=<prefix>/current   (the GAP9 SDK reads it with
#                                                -DCONFIG_TOOLCHAIN_LLVM=y; the
#                                                el SDK with toolchain=llvm)
#   PATH=$PATH:<prefix>/current/bin            (clang, ld.lld, llvm-*, gap9-llvm)
# and, unless --no-modify-rc, one line in ~/.bashrc (and ~/.zshrc if it
# exists) that sources env.sh.  Nothing else outside <prefix> is touched;
# update with  gap9-llvm update, uninstall with  gap9-llvm uninstall.
# Downloads: curl from the GitHub API (GAP9_LLVM_API, default https://api.github.com;
# the repository is public; $GITHUB_TOKEN or $GH_TOKEN is used
# when set, e.g. for API rate limits or a private fork), else the GitHub CLI.
# Exit status: 0 installed (or already installed), 1 failed, 2 bad option.
# Output: colours and the logo only on a terminal; NO_COLOR=1 turns colours
# off.  Plain bash; needs tar, gzip, sha256sum and curl + python3 (or gh).
set -euo pipefail

REPO_DEFAULT=EEESlab/llvm-project
REPO=${GAP9_LLVM_REPO:-$REPO_DEFAULT}
PKG_VERSION=        # the release's package version; set by package.sh in the released copy
CLANG_VER=23
TAG_PREFIX=gap9-llvm-
RC_MARK='# GAP9 LLVM (install-gap9-llvm.sh)'
MIN_SDK=5.22.8      # first GAP9 SDK release with CONFIG_TOOLCHAIN_LLVM

usage() {
  cat <<'EOF'
Install GAP9 LLVM: clang, ld.lld, llvm-* and a bundled libc/libm for GAP9 and el1.

  bash install.sh [options]

Which release (default: the one this script comes with, else the latest):
  --latest             the newest release
  --version <ver>      0.2 (the newest 0.2 build) or 0.2-<commit12>
  --commit <sha>       the release built from that commit
  --tag <tag>          a release tag (gap9-llvm-<version>)
  --from-file <tar.gz> install a tarball you already have (offline); checked
                       against <tar.gz>.sha256 if present, or --sha256
Other options:
  --pre                let --latest / --version pick pre-releases
  --sha256 <hex>       expected sha256 of the tarball
  --prefix <dir>       install root (default ~/.gap9-llvm)
  --repo <owner/name>  GitHub repository to download from
  --no-modify-rc       do not add "source <prefix>/env.sh" to ~/.bashrc/~/.zshrc
  --force              reinstall a version that is already installed
  --quiet, -q          print one line (the result, or the error)
  --yes, -y            ask nothing (no "run gap9-llvm doctor now?")
  -h, --help           this help

Installs into <prefix>/<version>, points <prefix>/current at it, writes
<prefix>/env.sh (exports GAP_RISCV_LLVM_TOOLCHAIN and adds bin/ to PATH) and
sources it from your shell rc file. Then, in the GAP9 SDK:
  cmake -B build -DCONFIG_TOOLCHAIN_LLVM=y
and in the el SDK:  make toolchain=llvm ...
Exit status: 0 installed (or already installed), 1 failed, 2 bad option.
EOF
}

# --- ui.sh begin (identical to share/gap9-llvm/ui.sh; package.sh checks) ---
# GAP9 LLVM terminal helpers: colours, symbols, check lines, spinner, box.
# shellcheck shell=bash
# Sourced by bin/gap9-llvm (installed as share/gap9-llvm/ui.sh).  The
# installer, which is downloaded on its own, carries an identical copy between
# its "ui.sh begin" and "ui.sh end" lines; package.sh checks that the
# two match.  Plain bash, no dependencies; every name starts with ui_ / UI_.
#
# ui_init sets:
#   UI_TTY    1 when stdout is a terminal
#   UI_COLOR  0 (none: NO_COLOR, TERM=dumb or not a tty), 256, or 24 (truecolor)
#   UI_UTF    1 when the locale is UTF-8 (otherwise ASCII symbols)
#   UI_COLS   terminal width (80 when unknown; $COLUMNS or 100 when not a tty)
# and the escape strings UI_B (bold) UI_D (dim) UI_0 (reset) UI_GRN UI_RED
# UI_YEL UI_ACC (accent blue), the symbols UI_OK UI_BAD UI_WARN UI_ARROW
# UI_SEP.

ui_init() {
  UI_TTY=0; [ -t 1 ] && UI_TTY=1
  UI_COLOR=0
  if [ "$UI_TTY" = 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-dumb}" != dumb ]; then
    case ${COLORTERM:-} in truecolor|24bit) UI_COLOR=24;; *) UI_COLOR=256;; esac
  fi
  UI_UTF=0
  case ${LC_ALL:-${LC_CTYPE:-${LANG:-}}} in *[Uu][Tt][Ff]-8*|*[Uu][Tt][Ff]8*) UI_UTF=1;; esac
  UI_COLS=''
  if [ "$UI_TTY" = 1 ]; then UI_COLS=$(tput cols 2>/dev/null || true); fi
  case $UI_COLS in ''|*[!0-9]*) if [ "$UI_TTY" = 1 ]; then UI_COLS=${COLUMNS:-80}; else UI_COLS=${COLUMNS:-100}; fi;; esac
  case $UI_COLS in ''|*[!0-9]*|0) UI_COLS=80;; esac
  UI_B='' UI_D='' UI_0='' UI_GRN='' UI_RED='' UI_YEL='' UI_ACC=''
  if [ "$UI_COLOR" != 0 ]; then
    UI_B=$'\e[1m' UI_D=$'\e[2m' UI_0=$'\e[0m'
    UI_GRN=$'\e[1;32m' UI_RED=$'\e[1;31m' UI_YEL=$'\e[1;33m'
    UI_ACC=$(ui_fg 46 109 180)
  fi
  if [ "$UI_UTF" = 1 ]; then UI_OK='✓' UI_BAD='✗' UI_WARN='!' UI_ARROW='→' UI_SEP='·'
  else UI_OK='ok' UI_BAD='x' UI_WARN='!' UI_ARROW='->' UI_SEP='-'; fi
  UI_PAD=0 UI_LINE='' UI_T0=''
}

# ui_c256 R G B: sets UI_C256 to the nearest xterm-256 colour index (6x6x6
# cube or grey ramp).  No subshell: the logo calls it for every cell.
ui_c256() {
  local r=$1 g=$2 b=$3 x ri gi bi cr cg cb avg gl gv d1 d2
  for x in r g b; do
    if [ "${!x}" -lt 48 ]; then printf -v "${x}i" 0
    elif [ "${!x}" -lt 115 ]; then printf -v "${x}i" 1
    else printf -v "${x}i" %d $(( (${!x} - 35) / 40 )); fi
  done
  cr=$(( ri ? 55 + 40 * ri : 0 )) cg=$(( gi ? 55 + 40 * gi : 0 )) cb=$(( bi ? 55 + 40 * bi : 0 ))
  avg=$(( (r + g + b) / 3 ))
  if [ $avg -lt 8 ]; then gl=0; elif [ $avg -gt 238 ]; then gl=23; else gl=$(( (avg - 8) / 10 )); fi
  gv=$(( 8 + 10 * gl ))
  d1=$(( (r-cr)*(r-cr) + (g-cg)*(g-cg) + (b-cb)*(b-cb) ))
  d2=$(( (r-gv)*(r-gv) + (g-gv)*(g-gv) + (b-gv)*(b-gv) ))
  if [ $d2 -lt $d1 ]; then UI_C256=$(( 232 + gl )); else UI_C256=$(( 16 + 36 * ri + 6 * gi + bi )); fi
}

# ui_esc 38|48 R G B: sets UI_ESC to the foreground (38) or background (48)
# escape for that colour in the current mode ('' without colour).
ui_esc() {
  case $UI_COLOR in
    24) UI_ESC=$'\e['"$1;2;$2;$3;$4m";;
    256) ui_c256 "$2" "$3" "$4"; UI_ESC=$'\e['"$1;5;${UI_C256}m";;
    *) UI_ESC='';;
  esac
}
ui_fg() { ui_esc 38 "$@"; printf '%s' "$UI_ESC"; }

# Milliseconds since the epoch, and the time since a start value ("1.2s").
ui_now() {
  if [ -n "${EPOCHREALTIME:-}" ]; then local t=${EPOCHREALTIME/[.,]/}; echo $(( t / 1000 ))
  else date +%s%3N; fi
}
ui_since() {
  local ms=$(( $(ui_now) - $1 ))
  [ $ms -lt 0 ] && ms=0
  printf '%d.%ds' $(( ms / 1000 )) $(( ms % 1000 / 100 ))
}

# ui_pad TEXT WIDTH: TEXT padded with spaces to WIDTH characters (printf
# pads by bytes, which is wrong for UTF-8).
ui_pad() {
  local s=$1 n=$(( $2 - ${#1} ))
  while [ $n -gt 0 ]; do s+=' '; n=$((n - 1)); done
  printf '%s' "$s"
}

# ~ for $HOME in a path shown to the user.
ui_tilde() {
  case $1 in "$HOME") echo '~';; "$HOME"/*) echo "~${1#"$HOME"}";; *) echo "$1";; esac
}

# ui_pending TEXT: start a check/step.  On a terminal it shows "  · TEXT"
# until ui_done replaces the line; elsewhere it prints nothing.
ui_pending() {
  UI_LINE=$1; UI_T0=$(ui_now)
  [ "$UI_TTY" = 1 ] && printf '\r\e[K  %s%s%s %s' "$UI_D" "$UI_SEP" "$UI_0" "$UI_LINE"
  return 0
}

# ui_spin PID [COUNT [UNIT]]: animate the pending line while PID runs,
# optionally with a counter ("123 files"): the number of entries under COUNT
# when it is a directory, else the number of lines of the file COUNT.
ui_spin() {
  local pid=$1 file=${2:-} unit=${3:-} n=0 extra frames
  if [ "$UI_TTY" != 1 ]; then return 0; fi
  if [ "$UI_UTF" = 1 ]; then frames=(⠋ ⠙ ⠹ ⠸ ⠼ ⠴ ⠦ ⠧ ⠇ ⠏); else frames=('|' '/' '-' '\'); fi
  while kill -0 "$pid" 2>/dev/null; do
    extra=''
    if [ -n "$file" ] && [ -d "$file" ]; then extra="  $(find "$file" -mindepth 1 2>/dev/null | wc -l | tr -d ' ') $unit"
    elif [ -n "$file" ] && [ -f "$file" ]; then extra="  $(wc -l < "$file" | tr -d ' ') $unit"; fi
    printf '\r\e[K  %s%s%s %s%s%s%s' "$UI_ACC" "${frames[n % ${#frames[@]}]}" "$UI_0" "$UI_LINE" "$UI_D" "$extra" "$UI_0"
    n=$((n + 1))
    sleep 0.1
  done
}

# ui_done ok|bad|warn TEXT [DETAIL [HINT]]
#   ok:   "  ✓ TEXT  DETAIL  1.2s"
#   bad:  "  ✗ TEXT  DETAIL" and "      → fix: HINT"
#   warn: "  ! TEXT  DETAIL" and "      → HINT"
# The time is shown when ui_pending started the line.  TEXT is padded to
# UI_PAD columns; DETAIL goes on its own line(s) when the line would not fit
# or DETAIL has several lines.
ui_done() {
  local st=$1 text=$2 detail=${3:-} hint=${4:-} sym col t='' line len l
  case $st in
    ok) sym=$UI_OK col=$UI_GRN;;
    bad) sym=$UI_BAD col=$UI_RED;;
    *) sym=$UI_WARN col=$UI_YEL;;
  esac
  if [ -n "$UI_T0" ] && [ "$UI_LINE" = "$text" ]; then t=$(ui_since "$UI_T0"); fi
  [ "$UI_TTY" = 1 ] && [ -n "$UI_LINE" ] && printf '\r\e[K'
  UI_LINE='' UI_T0=''
  line=$(ui_pad "$text" "$UI_PAD")
  len=$(( 4 + ${#line} + (${#detail} ? 2 + ${#detail} : 0) + (${#t} ? 2 + ${#t} : 0) ))
  if [ -n "$detail" ] && [ "$len" -le "$UI_COLS" ] && [[ $detail != *$'\n'* ]]; then
    printf '  %s%s%s %s  %s%s%s\n' "$col" "$sym" "$UI_0" "$line" "$detail" "${t:+  $UI_D}" "${t:+$t$UI_0}"
  else
    printf '  %s%s%s %s%s%s%s\n' "$col" "$sym" "$UI_0" "$line" "${t:+  $UI_D}" "${t:+$t$UI_0}" ""
    if [ -n "$detail" ]; then
      while IFS= read -r l; do printf '      %s%s%s\n' "$UI_D" "$l" "$UI_0"; done <<< "$detail"
    fi
  fi
  if [ -n "$hint" ]; then
    if [ "$st" = bad ]; then printf '      %s%s fix:%s %s\n' "$UI_ACC$UI_B" "$UI_ARROW" "$UI_0" "$hint"
    else printf '      %s%s%s %s\n' "$UI_ACC$UI_B" "$UI_ARROW" "$UI_0" "$hint"; fi
  fi
  return 0
}

# ui_section TITLE: a dim group heading in a checklist.
ui_section() { printf '%s%s%s\n' "$UI_D" "$1" "$UI_0"; }

# ui_box LINE...: a rounded box around the lines (the first one bold).  A
# line wider than the terminal gets an open box (left border only).
ui_box() {
  local l w=0 n=0 h v tl tr bl br open=0 i
  for l in "$@"; do [ ${#l} -gt $w ] && w=${#l}; done
  if [ "$UI_UTF" = 1 ]; then h='─' v='│' tl='╭' tr='╮' bl='╰' br='╯'; else h='-' v='|' tl='+' tr='+' bl='+' br='+'; fi
  [ $((w + 6)) -gt "$UI_COLS" ] && open=1
  local bar=''; for ((i = 0; i < w + 2; i++)); do bar+="$h"; done
  if [ $open = 1 ]; then printf '  %s%s%s%s\n' "$UI_ACC" "$tl" "$h$h" "$UI_0"
  else printf '  %s%s%s%s%s\n' "$UI_ACC" "$tl" "$bar" "$tr" "$UI_0"; fi
  for l in "$@"; do
    local s=$UI_0; [ $n = 0 ] && s=$UI_B
    if [ $open = 1 ]; then printf '  %s%s%s %s%s%s\n' "$UI_ACC" "$v" "$UI_0" "$s" "$l" "$UI_0"
    else printf '  %s%s%s %s%s%s %s%s%s\n' "$UI_ACC" "$v" "$UI_0" "$s" "$(ui_pad "$l" "$w")" "$UI_0" "$UI_ACC" "$v" "$UI_0"; fi
    n=$((n + 1))
  done
  if [ $open = 1 ]; then printf '  %s%s%s%s\n' "$UI_ACC" "$bl" "$h$h" "$UI_0"
  else printf '  %s%s%s%s%s\n' "$UI_ACC" "$bl" "$bar" "$br" "$UI_0"; fi
}

# ui_ask QUESTION DEFAULT(y|n): ask on the terminal, even under `curl | bash`
# (where stdin is the script): reads /dev/tty.  Returns 0 for yes.  Returns
# the default's answer with no question when there is no terminal.
ui_ask() {
  local q=$1 def=${2:-n} a=''
  if [ -t 0 ]; then
    printf '%s ' "$q"; read -r a || a=''
  elif (exec 3</dev/tty) 2>/dev/null; then
    printf '%s ' "$q"; read -r a < /dev/tty || a=''
  else
    [ "$def" = y ]; return
  fi
  case ${a:-$def} in [Yy]|[Yy][Ee][Ss]) return 0;; *) return 1;; esac
}

# ui_have_tty: 0 when a question can be asked (stdin or /dev/tty).
ui_have_tty() { [ -t 0 ] || (exec 3</dev/tty) 2>/dev/null; }
# --- ui.sh end ---

# --- steps ------------------------------------------------------------------------
STEP=0 NSTEPS=6 STEP_TEXT=install QUIET=0 NEW_PREFIX=0 TMP=''
step() {
  STEP=$((STEP + 1)); STEP_TEXT="[$STEP/$NSTEPS] $1"
  [ "$QUIET" = 1 ] || ui_pending "$STEP_TEXT"
}
step_ok() { [ "$QUIET" = 1 ] || ui_done ok "$STEP_TEXT" "${1:-}"; }
step_warn() { [ "$QUIET" = 1 ] || ui_done warn "$STEP_TEXT" "$1" "${2:-}"; }
# fail DETAIL FIX: red ✗ on the current step, a "→ fix" line, exit 1.
fail() {
  if [ "$QUIET" = 1 ]; then
    printf 'gap9-llvm install: error: %s (fix: %s)\n' "$1" "$2" >&2
  else
    ui_done bad "$STEP_TEXT" "$1" "$2" >&2
  fi
  exit 1
}
usage_error() { printf 'gap9-llvm install: %s (see --help)\n' "$1" >&2; exit 2; }

# rm -rf for paths this script created: only absolute, never / or $HOME.
rm_abs() {
  case $1 in /?*) ;; *) echo "gap9-llvm install: refusing to remove '$1'" >&2; exit 1;; esac
  [ "$1" != "$HOME" ] || { echo "gap9-llvm install: refusing to remove $HOME" >&2; exit 1; }
  rm -rf -- "$1"
}

# A path for a shell line the user copies: ~ when possible, quoted if needed.
shpath() {
  case $1 in *[[:space:]\"\'\$\`]*) printf '"%s"' "${1//\"/\\\"}";; *) ui_tilde "$1";; esac
}

banner() {
  local what=${WANT_DESC:-latest}
  if [ "$UI_TTY" = 1 ]; then printf '\n  %sGAP9 LLVM%s %s %s %s from %s\n\n' "$UI_B$UI_ACC" "$UI_0" "$UI_SEP" "$what" "$UI_SEP" "github.com/$REPO"
  else printf 'GAP9 LLVM %s from github.com/%s\n' "$what" "$REPO"; fi
}

# GAP9 SDK: $GAP_SDK_HOME, then common locations -> SDK SDK_FROM SDK_VER SDK_CFG.
find_sdk() {
  local d
  SDK='' SDK_FROM='' SDK_VER='' SDK_CFG=''
  local env_sdk=${GAP_SDK_HOME:-}; env_sdk=${env_sdk/#\~/$HOME}
  for d in "$env_sdk" "$HOME/gap_sdk" "$HOME/gap_sdk_release" "$HOME/gap9_sdk" \
           "$HOME/gap_sdk_private" /opt/gap_sdk /opt/gap9_sdk /usr/local/gap_sdk; do
    [ -n "$d" ] && [ -f "$d/utils/cmake/macros.cmake" ] && [ -d "$d/configs" ] || continue
    SDK=$(cd "$d" && pwd)
    if [ -n "${GAP_SDK_HOME:-}" ] && [ "$d" = "$env_sdk" ]; then SDK_FROM='$GAP_SDK_HOME'; else SDK_FROM=found; fi
    break
  done
  [ -n "$SDK" ] || return 1
  [ -f "$SDK/sdk_version" ] && SDK_VER=$(head -1 "$SDK/sdk_version" | tr -d '[:space:]')
  if [ -f "$SDK/configs/gap9_evk_audio.sh" ]; then SDK_CFG=$SDK/configs/gap9_evk_audio.sh
  else
    for d in "$SDK"/configs/gap9*.sh; do [ -f "$d" ] && { SDK_CFG=$d; break; }; done
  fi
  return 0
}

# --- release lookup ---------------------------------------------------------------
# GitHub API GET of $1 (a path under repos/$REPO) on stdout: curl (with
# $GITHUB_TOKEN / $GH_TOKEN when set), else the GitHub CLI.
TOKEN=${GITHUB_TOKEN:-${GH_TOKEN:-}}
api_get() {
  local auth=()
  [ -n "$TOKEN" ] && auth=(-H "Authorization: Bearer $TOKEN")
  if command -v curl >/dev/null 2>&1 && \
     curl -fsSL ${auth[@]+"${auth[@]}"} -H 'Accept: application/vnd.github+json' \
          "${GAP9_LLVM_API:-https://api.github.com}/repos/$REPO/$1" < /dev/null; then
    return 0
  fi
  command -v gh >/dev/null 2>&1 && gh api "repos/$REPO/$1" < /dev/null 2>/dev/null
}

# Pick the release that WANT_KIND/WANT names (latest | version | commit | tag)
# -> REL_TAG REL_ASSET REL_URL REL_SHA_URL (REL_SHA_URL '-' when missing).
# The asset URLs are the API ones (they work with a token for a private fork)
# when TOKEN is set, else the public browser_download_url.
find_release() {
  local json pages=() p
  if [ "$WANT_KIND" = tag ]; then
    json=$(api_get "releases/tags/$WANT") || return 1
    json="[$json]"
  else
    for p in 1 2 3; do
      pages+=("$(api_get "releases?per_page=100&page=$p")") || return 1
      [ "${pages[-1]}" = "[]" ] && break
    done
    json=$(printf '%s\n' "${pages[@]}" | python3 -I -c '
import json, sys
out = []
dec = json.JSONDecoder()
s = sys.stdin.read()
i = 0
while i < len(s):
    while i < len(s) and s[i].isspace(): i += 1
    if i >= len(s): break
    v, i = dec.raw_decode(s, i)
    out += v
print(json.dumps(out))')
  fi
  local sel
  sel=$(printf '%s' "$json" | python3 -I -c '
import json, re, sys
kind, want, pre, prefix, token = sys.argv[1:6]
rels = [r for r in json.load(sys.stdin)
        if r["tag_name"].startswith(prefix) and not r.get("draft")]
def ver(r): return r["tag_name"][len(prefix):]
def sha12(r):
    m = re.search(r"-([0-9a-f]{12})$", ver(r))
    return m.group(1) if m else ""
if kind == "latest":
    rels = [r for r in rels if pre == "1" or not r.get("prerelease")]
elif kind == "version":
    rels = [r for r in rels if ver(r) == want or
            (ver(r).startswith(want + "-") and re.fullmatch(r"[0-9a-f]{12}", ver(r)[len(want) + 1:])
             and (pre == "1" or not r.get("prerelease")))]
elif kind == "commit":
    w = want.lower()
    rels = [r for r in rels if sha12(r) and (sha12(r).startswith(w) or w.startswith(sha12(r)))
            or (r.get("target_commitish") or "").lower().startswith(w)]
rels.sort(key=lambda r: r.get("published_at") or "", reverse=True)
for r in rels:
    tar = [a for a in r["assets"] if a["name"].startswith(prefix) and a["name"].endswith("-linux-x86_64.tar.gz")]
    if not tar:
        continue
    t = tar[0]
    sha = [a for a in r["assets"] if a["name"] == t["name"] + ".sha256"]
    key = "url" if token == "1" else "browser_download_url"
    print(r["tag_name"], t["name"], t[key], sha[0][key] if sha else "-")
    break' "$WANT_KIND" "$WANT" "$PRE" "$TAG_PREFIX" "$([ -n "$TOKEN" ] && echo 1 || echo 0)") || return 1
  [ -n "$sel" ] || return 1
  read -r REL_TAG REL_ASSET REL_URL REL_SHA_URL <<< "$sel"
}

# Download URL $1 to file $2.
fetch() {
  local auth=() prog=(-sS)
  [ -n "$TOKEN" ] && auth=(-H "Authorization: Bearer $TOKEN")
  [ "$UI_TTY" = 1 ] && [ "$QUIET" = 0 ] && prog=(--progress-bar)
  curl -fL "${prog[@]}" ${auth[@]+"${auth[@]}"} -H 'Accept: application/octet-stream' -o "$2" "$1" < /dev/null
}

# Download the selected release into $1 -> ASSET.  curl when available, else
# gh release download.
download_release() {
  local dir=$1
  if command -v curl >/dev/null 2>&1; then
    fetch "$REL_URL" "$dir/$REL_ASSET" || return 1
    if [ "$REL_SHA_URL" != - ]; then fetch "$REL_SHA_URL" "$dir/$REL_ASSET.sha256" 2>/dev/null || return 1; fi
  else
    gh release download "$REL_TAG" -R "$REPO" -p "$REL_ASSET" -p "$REL_ASSET.sha256" -D "$dir" --clobber \
      < /dev/null >/dev/null 2>&1 || return 1
  fi
  ASSET=$REL_ASSET
}

# The shell rc files to hook env.sh into: ~/.bashrc always, ~/.zshrc if it exists.
rc_files() {
  echo "$HOME/.bashrc"
  [ -f "$HOME/.zshrc" ] && echo "$HOME/.zshrc"
  return 0
}

main() {
  local FROM_FILE='' SHA='' FORCE=0 YES=0 MODIFY_RC=1 PREFIX=${GAP9_LLVM_PREFIX:-$HOME/.gap9-llvm}
  WANT_KIND='' WANT='' PRE=0 WANT_DESC=''
  local nsel=0
  while [ $# -gt 0 ]; do
    case $1 in
      --tag|--version|--commit|--from-file|--sha256|--prefix|--repo)
        [ $# -ge 2 ] && [ -n "$2" ] || usage_error "$1 needs a value"
        case $1 in
          --tag) WANT_KIND=tag WANT=$2; nsel=$((nsel + 1));;
          --version) WANT_KIND=version WANT=${2#v}; nsel=$((nsel + 1));;
          --commit) WANT_KIND=commit WANT=$2; nsel=$((nsel + 1))
                    [[ $2 =~ ^[0-9a-fA-F]{7,40}$ ]] || usage_error "--commit needs 7 to 40 hex digits";;
          --from-file) FROM_FILE=$2; nsel=$((nsel + 1));;
          --sha256) SHA=$2;;
          --prefix) PREFIX=$2;;
          --repo) REPO=$2;;
        esac
        shift;;
      --latest) WANT_KIND=latest; nsel=$((nsel + 1));;
      --pre) PRE=1;;
      --no-modify-rc) MODIFY_RC=0;;
      --force) FORCE=1;;
      -q|--quiet) QUIET=1;;
      -y|--yes) YES=1;;
      -h|--help) usage; exit 0;;
      *) usage_error "unknown option $1";;
    esac
    shift
  done
  [ $nsel -le 1 ] || usage_error "give only one of --latest, --version, --commit, --tag, --from-file"
  # A released copy of this script installs its own release by default.
  if [ -z "$WANT_KIND" ] && [ -z "$FROM_FILE" ]; then
    if [ -n "$PKG_VERSION" ]; then WANT_KIND=tag WANT=$TAG_PREFIX$PKG_VERSION; else WANT_KIND=latest; fi
  fi
  case $WANT_KIND in
    tag) WANT_DESC=$WANT;; version) WANT_DESC="version $WANT";; commit) WANT_DESC="commit $WANT";;
    latest) WANT_DESC="latest release";; *) WANT_DESC=$(basename "$FROM_FILE");;
  esac

  ui_init
  UI_PAD=26
  local T_START; T_START=$(ui_now)
  [ "$QUIET" = 1 ] || banner

  # [1/6] -------------------------------------------------------------------------
  step "Checking this system"
  local os glibc t
  os="$(uname -s) $(uname -m)"
  [ "$os" = "Linux x86_64" ] || fail "only Linux x86_64 is supported (this is $os)" \
    "use a Linux x86_64 machine, or WSL 2 on Windows"
  for t in tar gzip sha256sum; do
    command -v "$t" >/dev/null 2>&1 || fail "$t is missing" "sudo apt install coreutils tar gzip"
  done
  if [ -z "$FROM_FILE" ]; then
    command -v python3 >/dev/null 2>&1 || fail "python3 is missing (needed to read the release list)" \
      "sudo apt install python3, or download the tarball and use --from-file"
    command -v curl >/dev/null 2>&1 || command -v gh >/dev/null 2>&1 \
      || fail "neither curl nor gh is available to download the release" \
              "sudo apt install curl, or download the tarball and use --from-file"
  fi
  glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
  if [ -n "$glibc" ] && [ "$(printf '%s\n2.35\n' "$glibc" | sort -V | head -1)" != 2.35 ]; then
    fail "glibc $glibc is too old (2.35 or newer is needed)" "use Ubuntu 22.04 or newer (native or WSL)"
  fi
  [ -e "$PREFIX" ] || NEW_PREFIX=1
  mkdir -p "$PREFIX" 2>/dev/null && PREFIX=$(cd "$PREFIX" && pwd) && [ -w "$PREFIX" ] \
    || fail "cannot create or write $PREFIX" "choose a writable directory with --prefix <dir>"
  [ "$NEW_PREFIX" = 1 ] && NEW_PREFIX=$PREFIX
  step_ok "$os $UI_SEP glibc ${glibc:-?}"

  TMP=$(mktemp -d "$PREFIX/.install.XXXXXX")
  # On exit: remove the temp dir, and the prefix if this run created it and
  # it is still empty (a failed first install).
  trap 'rm_abs "$TMP"; if [ "$NEW_PREFIX" != 0 ]; then rmdir -- "$NEW_PREFIX" 2>/dev/null || true; fi' EXIT

  # [2/6] -------------------------------------------------------------------------
  local TARBALL ASSET=''
  step "Downloading"
  if [ -n "$FROM_FILE" ]; then
    [ -f "$FROM_FILE" ] || fail "$FROM_FILE not found" "give the path of a gap9-llvm-*-linux-x86_64.tar.gz to --from-file"
    TARBALL=$(cd "$(dirname "$FROM_FILE")" && pwd)/$(basename "$FROM_FILE")
    step_ok "local file $(ui_tilde "$TARBALL") ($(du -m "$TARBALL" | cut -f1) MB)"
  else
    find_release || fail "no release for $WANT_DESC with a linux-x86_64 tarball on github.com/$REPO" \
      "see https://github.com/$REPO/releases (--latest installs the newest one; set GITHUB_TOKEN if the API rate limit was hit)"
    [ "$QUIET" = 1 ] || [ "$UI_TTY" != 1 ] || printf '\r\e[K'
    download_release "$TMP" \
      || fail "cannot download $REL_ASSET ($REL_TAG) from github.com/$REPO" "check the network and retry, or download it and use --from-file"
    TARBALL=$TMP/$ASSET
    step_ok "$ASSET ($(du -m "$TARBALL" | cut -f1) MB)"
  fi
  if [ -z "$SHA" ] && [ -f "$TARBALL.sha256" ]; then SHA=$(awk '{print $1; exit}' "$TARBALL.sha256"); fi

  # [3/6] -------------------------------------------------------------------------
  step "Verifying checksum"
  if [ -n "$SHA" ]; then
    local got; got=$(sha256sum "$TARBALL" | awk '{print $1}')
    [ "$got" = "$SHA" ] || fail "sha256 mismatch: expected ${SHA:0:16}..., got ${got:0:16}..." \
      "download the tarball again; if you passed --sha256, check its value"
    step_ok "sha256 ${got:0:16}... matches"
  else
    step_warn "not verified: no .sha256 next to the tarball and no --sha256" \
      "pass --sha256 <hex> from the release page to verify it"
  fi

  # [4/6] -------------------------------------------------------------------------
  step "Unpacking"
  mkdir -p "$TMP/x"
  if [ "$QUIET" = 0 ] && [ "$UI_TTY" = 1 ]; then
    tar -C "$TMP/x" -xvzf "$TARBALL" > "$TMP/files" 2> "$TMP/tar.err" < /dev/null &
    local pid=$!
    ui_spin "$pid" "$TMP/x" files
    wait "$pid" || fail "cannot unpack: $(head -1 "$TMP/tar.err")" "download the tarball again (it may be truncated); check free disk space (df -h)"
  else
    tar -C "$TMP/x" -xvzf "$TARBALL" > "$TMP/files" 2> "$TMP/tar.err" < /dev/null \
      || fail "cannot unpack: $(head -1 "$TMP/tar.err")" "download the tarball again (it may be truncated); check free disk space (df -h)"
  fi
  local TOP VERSION DEST NEW=0 nfiles
  nfiles=$(wc -l < "$TMP/files" | tr -d ' ')
  TOP=$(ls "$TMP/x")
  { [ "$(echo "$TOP" | wc -l)" = 1 ] && [ -f "$TMP/x/$TOP/VERSION" ]; } \
    || fail "$(basename "$TARBALL") is not a GAP9 LLVM package" "use a gap9-llvm-*-linux-x86_64.tar.gz from https://github.com/$REPO/releases"
  [ -f "$TMP/x/$TOP/lib/clang-runtimes/riscv32-unknown-elf/lib/libm.a" ] \
    || fail "$(basename "$TARBALL") has no bundled C library" "use a release tarball made by gap9/ci/package.sh"
  VERSION=$(sed -n 1p "$TMP/x/$TOP/VERSION")
  case $VERSION in ''|*/*|.*|*[[:space:]]*) fail "bad version '$VERSION' in the package" "use an official release tarball";; esac
  DEST=$PREFIX/$VERSION
  if [ -e "$DEST" ] && [ "$FORCE" = 1 ]; then rm_abs "$DEST"; fi
  if [ -e "$DEST" ]; then
    step_ok "$VERSION is already installed in $(ui_tilde "$DEST"); kept (--force reinstalls)"
  else
    mv "$TMP/x/$TOP" "$DEST"; NEW=1
    step_ok "$nfiles files $UI_SEP $VERSION $UI_ARROW $(ui_tilde "$DEST")"
  fi

  # [5/6] -------------------------------------------------------------------------
  step "Testing clang"
  local cver obj=$TMP/probe.o elf=$TMP/probe.elf
  local gap9=(--target=riscv32-unknown-elf -march=rv32imc_xgap9 -mabi=ilp32 -mno-relax -mPE=8 -O2)
  if ! cver=$("$DEST/bin/clang" --version 2>&1 < /dev/null | head -1); then cver=''; fi
  case $cver in *"clang version"*) ;; *)
    [ "$NEW" = 1 ] && rm_abs "$DEST"
    fail "bin/clang does not run here: ${cver:-no output}" "check glibc 2.35+ (ldd --version); report it at https://github.com/$REPO/issues";;
  esac
  cver=$(printf '%s' "$cver" | sed -n 's/.*clang version \([0-9][0-9.]*\).*/\1/p')
  cat > "$TMP/probe.c" <<'EOF'
#include <stdint.h>
#include <math.h>
float gap9_llvm_probe(const float *v, int n) {
  float s = 0;
  for (int i = 0; i < n; i++) s += sqrtf(v[i]) * sinf(v[i]);
  return s + __builtin_pulp_CoreCount();
}
EOF
  # Compile with the bundled headers, link with the bundled libm and compiler
  # runtime (the compiler-rt builtins, or the libgcc of a release before them).
  local rtlib
  rtlib=$("$DEST/bin/clang" "${gap9[@]}" -rtlib=compiler-rt -print-libgcc-file-name 2>/dev/null) || rtlib=
  [ -f "$rtlib" ] || rtlib=-lgcc
  { "$DEST/bin/clang" "${gap9[@]}" -c "$TMP/probe.c" -o "$obj" \
    && "$DEST/bin/clang" "${gap9[@]}" -fuse-ld=lld -nostartfiles -nostdlib -Wl,--entry=gap9_llvm_probe \
         "$obj" -lm -lc "$rtlib" -o "$elf"; } > "$TMP/probe.log" 2>&1 < /dev/null || true
  if [ ! -s "$elf" ] || ! "$DEST/bin/llvm-nm" "$elf" 2>/dev/null | grep -q ' sinf$'; then
    [ "$NEW" = 1 ] && rm_abs "$DEST"
    fail "compiling and linking a GAP9 C file with libm failed: $(grep -m1 -i 'error' "$TMP/probe.log" || head -1 "$TMP/probe.log")" \
      "run it by hand to see the full error: $DEST/bin/clang --target=riscv32-unknown-elf -march=rv32imc_xgap9 -c x.c"
  fi
  step_ok "clang $cver compiled a GAP9 C file and ld.lld linked it with the bundled libm"
  ln -sfn "$VERSION" "$PREFIX/current"

  # [6/6] -------------------------------------------------------------------------
  step "Setting up your shell"
  local ENV_SH=$PREFIX/env.sh rc rc_done=() rc_line
  cat > "$ENV_SH" <<EOF
# GAP9 LLVM environment (written by the GAP9 LLVM installer). Source it from
# bash or zsh. The GAP9 SDK uses GAP_RISCV_LLVM_TOOLCHAIN when an application
# is configured with -DCONFIG_TOOLCHAIN_LLVM=y, the el SDK with toolchain=llvm.
export GAP_RISCV_LLVM_TOOLCHAIN="$PREFIX/current"
case ":\$PATH:" in
  *":\$GAP_RISCV_LLVM_TOOLCHAIN/bin:"*) ;;
  *) export PATH="\$PATH:\$GAP_RISCV_LLVM_TOOLCHAIN/bin" ;;
esac
EOF
  rc_line="[ -f $(shpath "$ENV_SH") ] && . $(shpath "$ENV_SH")  $RC_MARK"
  if [ "$MODIFY_RC" = 1 ]; then
    while IFS= read -r rc; do
      if [ -f "$rc" ] && grep -qF "$RC_MARK" "$rc"; then rc_done+=("$(ui_tilde "$rc") (already)"); continue; fi
      printf '\n%s\n' "$rc_line" >> "$rc" && rc_done+=("$(ui_tilde "$rc")")
    done < <(rc_files)
    step_ok "$(ui_tilde "$ENV_SH"), sourced from ${rc_done[*]}"
  else
    step_warn "$(ui_tilde "$ENV_SH") written; no rc file changed (--no-modify-rc)" \
      "add to your shell rc:  $rc_line"
  fi

  # SDK check (informational) -------------------------------------------------------
  # An SDK without the option does not fail on -DCONFIG_TOOLCHAIN_LLVM=y: its
  # kconfig skips unknown symbols, so the build silently uses GCC.  Say so loudly.
  local sdk_msg='' sdk_ok=0 sdk_old=0
  if find_sdk; then
    if grep -q 'TOOLCHAIN_LLVM' "$SDK/utils/kconfig/compiler/compiler.kconfig" 2>/dev/null; then
      sdk_ok=1 sdk_msg="GAP9 SDK ${SDK_VER:-} in $(ui_tilde "$SDK") supports CONFIG_TOOLCHAIN_LLVM"
    else
      sdk_old=1 sdk_msg="GAP9 SDK ${SDK_VER:+$SDK_VER }in $(ui_tilde "$SDK") is too old: GAP9 LLVM needs $MIN_SDK or newer"
    fi
  else
    sdk_msg="no GAP9 SDK found (GAP_SDK_HOME is ${GAP_SDK_HOME:-not set})"
  fi

  # Summary ------------------------------------------------------------------------
  local size total lines=()
  size=$(du -sm "$DEST" | cut -f1)
  total=$(ui_since "$T_START"); total=${total%s}
  if [ "$QUIET" = 1 ]; then
    if [ "$NEW" = 1 ]; then printf '%s%s%s GAP9 LLVM %s installed in %s (%s MB, %s s)\n' "$UI_GRN" "$UI_OK" "$UI_0" "$VERSION" "$DEST" "$size" "$total"
    else printf '%s%s%s GAP9 LLVM %s is already installed in %s (use --force to reinstall)\n' "$UI_GRN" "$UI_OK" "$UI_0" "$VERSION" "$DEST"; fi
    [ $sdk_old = 0 ] || printf '%s%s%s %s; until then -DCONFIG_TOOLCHAIN_LLVM=y is ignored and builds use GCC\n' "$UI_YEL" "$UI_WARN" "$UI_0" "$sdk_msg" >&2
    return 0
  fi
  if [ "$NEW" = 1 ]; then lines+=("$UI_OK Installed in $total s"); else lines+=("$UI_OK Already installed (checked in $total s)"); fi
  lines+=("" "$VERSION $UI_ARROW $(ui_tilde "$DEST") ($size MB)"
          "GAP_RISCV_LLVM_TOOLCHAIN=$(ui_tilde "$PREFIX/current")" "")
  lines+=("This shell:   source $(shpath "$ENV_SH")   (new shells: automatic)")
  lines+=("GAP9 SDK app: cmake -B build -DCONFIG_TOOLCHAIN_LLVM=y" "              cmake --build build"
          "el SDK app:   make toolchain=llvm target=<target> all run" "")
  lines+=("$sdk_msg" "")
  lines+=("Check        gap9-llvm doctor" "Update       gap9-llvm update"
          "Uninstall    gap9-llvm uninstall")
  echo
  ui_box "${lines[@]}"
  if [ $sdk_old = 1 ]; then
    echo
    ui_done warn "Your GAP9 SDK is too old for GAP9 LLVM" \
      "SDK ${SDK_VER:-(version unknown)} in $(ui_tilde "$SDK") has no CONFIG_TOOLCHAIN_LLVM option. It ignores
-DCONFIG_TOOLCHAIN_LLVM=y without an error and builds with GCC." \
      "update the GAP9 SDK to $MIN_SDK or newer before building with GAP9 LLVM"
  fi

  if [ "$YES" = 0 ] && [ "$UI_TTY" = 1 ] && [ $sdk_ok = 1 ] && [ -n "$SDK_CFG" ] && ui_have_tty; then
    echo
    if ui_ask "Run gap9-llvm doctor now? It builds helloworld with GAP9 LLVM (~30 s) [Y/n]" y; then
      echo
      # The SDK config is sourced in a subshell, as the user would; its own
      # output is hidden.  stdin is /dev/null: under curl | bash it is this script.
      (
        set +eu
        # shellcheck disable=SC1090
        . "$SDK_CFG" > /dev/null 2>&1
        . "$ENV_SH"
        "$DEST/bin/gap9-llvm" doctor
      ) < /dev/null || true
    fi
  fi
  return 0
}

main "$@"
