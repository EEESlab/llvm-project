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
