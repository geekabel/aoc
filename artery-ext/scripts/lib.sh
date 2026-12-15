# shellcheck shell=bash
# Shared functions of the workstation scripts. Sourced after TASK (and TASK_FOLDER) are set, never run on its own.
#
# Settings read from the environment (all optional):
#   AOC_SIM          install folder of Artery, OMNeT++ and SUMO     (default: $HOME/aoc-sim)
#   AOC_PYTHON       the Python of the venv where the package aoc is installed (default: <repo>/.venv/bin/python)
#   AOC_JOBS         runs in parallel, and compile jobs             (default: from the CPU and the RAM)
#   AOC_NTFY_TOPIC   ntfy.sh topic that receives the report         (default: none)
#   AOC_NTFY_SERVER  ntfy server                                    (default: https://ntfy.sh)

# ---- a clean environment: conda and old OMNeT++ paths break the tools; the display stays for --gui
if [ -z "${AOC_CLEAN_ENV:-}" ]; then
    keep=()
    for v in HOME USER LOGNAME TERM DISPLAY WAYLAND_DISPLAY XAUTHORITY QT_QPA_PLATFORM \
             XDG_RUNTIME_DIR XDG_SESSION_TYPE DBUS_SESSION_BUS_ADDRESS \
             http_proxy https_proxy ftp_proxy no_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY NO_PROXY ALL_PROXY \
             SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE GIT_SSL_CAINFO PIP_CERT PIP_INDEX_URL PIP_TRUSTED_HOST REQUESTS_CA_BUNDLE; do
        [ -n "${!v:-}" ] && keep+=("$v=${!v}")
    done
    for name in $(compgen -A variable AOC_); do
        [ -n "${!name:-}" ] && keep+=("$name=${!name}")
    done
    exec env -i "${keep[@]}" AOC_CLEAN_ENV=1 LANG=C.UTF-8 LC_ALL=C.UTF-8 \
        PATH=/usr/sbin:/usr/bin:/sbin:/bin bash "$0" "$@"
fi

set -u
set -o pipefail
umask 022

# ---- places
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AOC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"              # the repository
EXT_SRC="$AOC_DIR/artery-ext"
AOC_SIM="${AOC_SIM:-$HOME/aoc-sim}"
AOC_PYTHON="${AOC_PYTHON:-$AOC_DIR/.venv/bin/python}"
AOC_NTFY_TOPIC="${AOC_NTFY_TOPIC:-}"
AOC_NTFY_SERVER="${AOC_NTFY_SERVER:-https://ntfy.sh}"
ARTERY_DIR="$AOC_SIM/artery"
BUILD_DIR="$ARTERY_DIR/build"
ENV_FILE="$AOC_SIM/env.sh"
EXT_DIR="$ARTERY_DIR/scenarios/aoc"
CMAKE_FILE="$ARTERY_DIR/scenarios/CMakeLists.txt"
LIB="$BUILD_DIR/scenarios/aoc/libartery_aoc.so"
TASK_DIR="$AOC_SIM/${TASK_FOLDER:-$TASK}"      # the folder of the task in the install (the old task codes stay)
LOG_DIR="$TASK_DIR/logs"
REPORT="$TASK_DIR/report.txt"
TAG="$(printf '%s' "$TASK" | tr '[:lower:]' '[:upper:]')"

if [ -t 1 ]; then G=$'\033[32m'; R=$'\033[31m'; Y=$'\033[33m'; N=$'\033[0m'; else G=""; R=""; Y=""; N=""; fi
say()  { printf '%s\n' "[$TAG $(date +%H:%M:%S)] $*"; }
warn() { printf '%s\n' "${Y}[$TAG $(date +%H:%M:%S)] WARNING: $*${N}"; }
fmt_dur() { printf '%dm%02ds' $(($1 / 60)) $(($1 % 60)); }

default_jobs() {
    local cores mem_kb by_mem
    cores="$(nproc 2>/dev/null || echo 2)"
    mem_kb="$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 4000000)"
    by_mem=$((mem_kb / 1900000))
    [ "$by_mem" -lt 1 ] && by_mem=1
    [ "$cores" -gt "$by_mem" ] && cores="$by_mem"
    echo "$cores"
}
AOC_JOBS="${AOC_JOBS:-$(default_jobs)}"

# ---- messages that leave the computer
scrub() {
    local u="${USER:-$(id -un)}" h
    h="$(hostname 2>/dev/null || echo host)"
    sed -e "s|$HOME|~|g" -e "s|\b$u\b|USER|g" -e "s|\b$h\b|HOST|g"
}

RELAY_OK=0
relay() {
    local title="$1" body="$2"
    RELAY_OK=0
    [ -n "$AOC_NTFY_TOPIC" ] || return 0
    body="$(printf '%s' "$body" | scrub)"
    body="${body:0:3400}"
    if command -v curl >/dev/null 2>&1; then
        printf '%s' "$body" | curl -fsS -m 20 -H "Title: $title" --data-binary @- \
            "$AOC_NTFY_SERVER/$AOC_NTFY_TOPIC" >/dev/null 2>&1 && RELAY_OK=1
    elif command -v wget >/dev/null 2>&1; then
        wget -q -T 20 -t 1 -O /dev/null --header="Title: $title" --post-data="$body" \
            "$AOC_NTFY_SERVER/$AOC_NTFY_TOPIC" >/dev/null 2>&1 && RELAY_OK=1
    fi
    return 0
}

relay_status() {
    [ -n "$AOC_NTFY_TOPIC" ] || return 0
    if [ "$RELAY_OK" = 1 ]; then say "Relay: the result was sent."
    else warn "Relay: the result could not be sent. Paste the report in the chat."; fi
}

desktop_notify() {
    command -v notify-send >/dev/null 2>&1 || return 0
    notify-send -u "$1" -t 0 "$2" "$3" >/dev/null 2>&1 || true
    printf '\a'
}

# ---- the report
STEP_LINES=""
step_done() { STEP_LINES="${STEP_LINES}  $(printf '%-14s %-8s %s' "$1" "$2" "$3")"$'\n'; }

versions() {
    local o s cxx
    o="$(command -v opp_run 2>/dev/null)"; [ -n "$o" ] && o="$(basename "$(dirname "$(dirname "$o")")")"
    s="$(sumo --version 2>/dev/null | head -n 1)"
    printf 'omnetpp:  %s\n' "${o:-not found}"
    printf 'sumo:     %s\n' "${s:-not found}"
    printf 'artery:   %s\n' "$(git -C "$ARTERY_DIR" log -1 --format='%h %cs' 2>/dev/null || echo unknown)"
    printf 'aoc:      %s\n' "$(git -C "$AOC_DIR" log -1 --format='%h %cs' 2>/dev/null || echo unknown)"
    cxx="$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -n 1)"
    printf 'compiler: %s %s\n' "${cxx:-unknown}" "$([ -n "$cxx" ] && "$cxx" -dumpfullversion 2>/dev/null | head -n 1)"
    printf 'python:   %s\n' "$("$AOC_PYTHON" --version 2>&1 || echo "not found")"
}

REPORT_TEXT=""
# $1 verdict, $2 results folder, $3 one line on the scenario, $4 summary, $5 extra text
write_report() {
    REPORT_TEXT="$({
        echo "===== $TAG REPORT BEGIN ====="
        echo "result:   $1"
        echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
        echo "script:   $(basename "$0")"
        versions
        [ -n "$3" ] && echo "scenario: $3"
        echo "results:  $2"
        [ -n "$STEP_LINES" ] && { echo "steps:"; printf '%s' "$STEP_LINES"; }
        [ -n "$4" ] && printf '%s\n' "$4"
        [ -n "$5" ] && printf '%s\n' "$5"
        echo "===== $TAG REPORT END ====="
    })"
    if [ -d "$AOC_SIM" ] && mkdir -p "$TASK_DIR" 2>/dev/null; then
        printf '%s\n' "$REPORT_TEXT" > "$REPORT" 2>/dev/null || true
    fi
}

SCENARIO_LINE=""
# $1 reason, $2 what to do, $3 results folder or "", $4 log excerpt or ""
finish_fail() {
    local extra="reason:   $1"$'\n'"what to do: $2"
    [ -n "${4:-}" ] && extra="$extra"$'\n'"$4"
    write_report "FAIL" "${3:-none}" "$SCENARIO_LINE" "" "$extra" 2>/dev/null
    echo
    printf '%s\n' "$REPORT_TEXT"
    printf '%s\n' "${R}[$TAG $(date +%H:%M:%S)] $TAG FAIL: $1${N}"
    printf '%s\n' "[$TAG $(date +%H:%M:%S)] What to do: $2"
    relay "$TAG FAIL" "$REPORT_TEXT"
    relay_status
    desktop_notify critical "$TAG FAIL" "$1"
    exit 1
}

# $1 verdict (PASS or a longer PASS line), $2 results folder, $3 summary, $4 extra text, $5 desktop message
finish_pass() {
    write_report "$1" "$2" "$SCENARIO_LINE" "$3" "$4"
    echo
    printf '%s\n' "$REPORT_TEXT"
    printf '%s\n' "${G}[$TAG $(date +%H:%M:%S)] $TAG PASS. Report: $REPORT${N}"
    relay "$TAG PASS" "$REPORT_TEXT"
    relay_status
    desktop_notify normal "$TAG PASS" "$5"
}

# the lines of a log that matter: the errors, else the end
excerpt() {
    local e
    e="$(grep -n -E ' error |: error:|Error [0-9]|CMake Error|fatal error|No such file|ERROR:|Could not' "$1" 2>/dev/null \
         | cut -c1-300 | head -n 12)"
    if [ -n "$e" ]; then printf '%s\n' "$e"; else grep -v '^[[:space:]]*$' "$1" 2>/dev/null | tail -n 10 | cut -c1-300; fi
}

log_tail() { grep -v '^[[:space:]]*$' "$1" 2>/dev/null | tail -n "${2:-10}" | cut -c1-300; }

# ---- the install
# the checks every task needs before it changes anything; $@ the programs that must be on the PATH
check_install() {
    [ -f "$ENV_FILE" ] || finish_fail "The file $ENV_FILE does not exist." \
        "Artery is not installed in $AOC_SIM. Run install.sh first, or set AOC_SIM to the right folder." "" ""
    if [ ! -f "$BUILD_DIR/CMakeCache.txt" ] || [ ! -f "$ARTERY_DIR/tools/run_artery.py" ] || [ ! -f "$CMAKE_FILE" ]; then
        finish_fail "Artery is not built in $ARTERY_DIR." "Run: bash install.sh --verify   and fix what it reports." "" ""
    fi
    if [ ! -f "$ARTERY_DIR/src/artery/envmod/service/CpService.ned" ] \
       || [ ! -f "$BUILD_DIR/src/artery/envmod/libartery_envmod.so" ]; then
        finish_fail "This Artery build has no collective perception service." "Run: bash install.sh --redo artery_build" "" ""
    fi
    getent hosts localhost >/dev/null 2>&1 \
        || finish_fail "The name 'localhost' does not resolve on this machine." "Add '127.0.0.1 localhost' to /etc/hosts." "" ""
    set +u
    # shellcheck disable=SC1090
    . "$ENV_FILE" >/dev/null 2>&1
    set -u
    local tool
    for tool in "$@"; do
        command -v "$tool" >/dev/null 2>&1 \
            || finish_fail "The program '$tool' was not found after loading $ENV_FILE." "Run: bash install.sh --verify" "" ""
    done
    mkdir -p "$LOG_DIR" || finish_fail "Cannot create $LOG_DIR." "Check the rights of $AOC_SIM." "" ""
}

check_python() {
    "$AOC_PYTHON" -c 'import aoc, pandas, pyarrow' >/dev/null 2>&1 \
        || finish_fail "The package aoc is not installed for $AOC_PYTHON." \
            "In the repository: python3 -m venv .venv && source .venv/bin/activate && make install. Or set AOC_PYTHON." "" ""
}

# ---- files copied from the repository into Artery; CHANGED=1 when one of them differs
CHANGED=0
# copy_file SOURCE DEST
copy_file() {
    [ -f "$1" ] || return 1
    if [ -f "$2" ] && cmp -s "$1" "$2"; then return 0; fi
    cp -p "$1" "$2" || return 1
    CHANGED=1
}
# copy_files DEST_DIR SOURCE...
copy_files() {
    local dest="$1" f
    shift
    mkdir -p "$dest" || return 1
    for f in "$@"; do copy_file "$f" "$dest/$(basename "$f")" || return 1; done
}

install_sources() { copy_files "$EXT_DIR" "$EXT_SRC"/aoc/*; }

patch_cmake() {
    grep -q 'add_subdirectory(aoc)' "$CMAKE_FILE" && return 0
    [ -f "$CMAKE_FILE.aoc-backup" ] || cp -p "$CMAKE_FILE" "$CMAKE_FILE.aoc-backup" || return 1
    printf '\n# AoC extension\nif(WITH_ENVMOD)\n    add_subdirectory(aoc)\nendif()\n' >> "$CMAKE_FILE" || return 1
    CHANGED=1
}

# three methods of CpService become protected and virtual, so that AocCpService can override them
patch_cpservice() {
    local patch="$EXT_DIR/cpservice-protected.patch" header="$ARTERY_DIR/src/artery/envmod/service/CpService.h"
    [ -f "$header" ] || return 1
    grep -q 'virtual bool checkPerceivedObjectTrigger' "$header" && return 0
    [ -f "$header.aoc-backup" ] || cp -p "$header" "$header.aoc-backup" || return 1
    if [ -d "$ARTERY_DIR/.git" ] && git -C "$ARTERY_DIR" apply "$patch" >/dev/null 2>&1; then :
    elif ( cd "$ARTERY_DIR" && patch -p1 --forward --silent < "$patch" ) >/dev/null 2>&1; then :
    else return 1; fi
    grep -q 'virtual bool checkPerceivedObjectTrigger' "$header" || return 1
    CHANGED=1
}

# the step "sources and build": the extension installed in scenarios/aoc and compiled when something changed
build_sources() {
    local t0
    t0=$(date +%s)
    CHANGED=0
    install_sources || finish_fail "Cannot write the AoC sources to $EXT_DIR." "Check the rights of the Artery folder." "" ""
    patch_cmake || finish_fail "Cannot change $CMAKE_FILE." "Check the rights of the Artery folder." "" ""
    patch_cpservice || finish_fail "Cannot patch src/artery/envmod/service/CpService.h of Artery." \
        "Check that the Artery sources are the pinned commit (install.sh) and that git or patch is installed." "" ""
    step_done "sources" "OK" "$([ "$CHANGED" = 1 ] && echo "installed in scenarios/aoc" || echo "already up to date")"
    if [ "$CHANGED" = 0 ] && [ -f "$LIB" ] && grep -q 'scenarios/aoc' "$BUILD_DIR/run-artery.ini" 2>/dev/null \
       && nm -D "$LIB" 2>/dev/null | grep -q 'AocCpService.*ageLimit'; then
        step_done "build" "OK" "already built"
        return 0
    fi
    say "Building the AoC sources with $AOC_JOBS jobs. Logs: $LOG_DIR/cmake.log and build.log"
    if ! ( cd "$ARTERY_DIR" && cmake -S . -B build ) > "$LOG_DIR/cmake.log" 2>&1; then
        step_done "build" "FAILED" "cmake configure"
        finish_fail "CMake could not configure Artery with the AoC sources." "Read $LOG_DIR/cmake.log." "" \
            "log excerpt:"$'\n'"$(excerpt "$LOG_DIR/cmake.log")"
    fi
    if ! ( cd "$ARTERY_DIR" && cmake --build build --target aoc -j "$AOC_JOBS" ) > "$LOG_DIR/build.log" 2>&1; then
        step_done "build" "FAILED" "compile"
        finish_fail "The AoC sources did not compile." "Read $LOG_DIR/build.log." "" \
            "log excerpt:"$'\n'"$(excerpt "$LOG_DIR/build.log")"
    fi
    if [ ! -f "$LIB" ] || ! grep -q 'scenarios/aoc' "$BUILD_DIR/run-artery.ini" 2>/dev/null; then
        step_done "build" "FAILED" "library not registered"
        finish_fail "The build ended but the AoC library is not registered in run-artery.ini." "Paste the report in the chat." \
            "" "log excerpt:"$'\n'"$(tail -n 8 "$LOG_DIR/cmake.log" | cut -c1-300)"
    fi
    step_done "build" "OK" "$(fmt_dur $(( $(date +%s) - t0 )))"
}

# ---- the roads of the scenarios
# build_road DIR NAME [netconvert options...]: NAME.net.xml from NAME.nod.xml and NAME.edg.xml (and NAME.con.xml when there)
build_road() {
    local dir="$1" name="$2" con=()
    shift 2
    [ -f "$dir/$name.con.xml" ] && con=(--connection-files "$name.con.xml")
    if ! ( cd "$dir" && netconvert --node-files "$name.nod.xml" --edge-files "$name.edg.xml" "${con[@]}" \
             --proj.utm "$@" --output-file "$name.net.xml" ) > "$LOG_DIR/netconvert.log" 2>&1; then
        step_done "scenario" "FAILED" "netconvert"
        finish_fail "netconvert could not build the road." "Read $LOG_DIR/netconvert.log." "" \
            "log excerpt:"$'\n'"$(excerpt "$LOG_DIR/netconvert.log")"
    fi
    grep -q 'projParameter="+proj=utm' "$dir/$name.net.xml" || {
        step_done "scenario" "FAILED" "no UTM projection in the road file"
        finish_fail "The road file has no UTM projection: Artery could not convert positions to latitude and longitude." \
            "Paste the report in the chat." "" "location line:"$'\n'"$(grep -m1 '<location' "$dir/$name.net.xml" | cut -c1-300)"
    }
}

# build_buildings DIR NAME: NAME.poly.xml from NAME.poly.geo.xml, placed on the road
build_buildings() {
    if ! ( cd "$1" && polyconvert --net-file "$2.net.xml" --xml-files "$2.poly.geo.xml" --output-file "$2.poly.xml" ) \
           > "$LOG_DIR/polyconvert.log" 2>&1; then
        step_done "scenario" "FAILED" "polyconvert"
        finish_fail "polyconvert could not place the buildings." "Read $LOG_DIR/polyconvert.log." "" \
            "log excerpt:"$'\n'"$(excerpt "$LOG_DIR/polyconvert.log")"
    fi
}

# ---- the runs
# run_artery SCENARIO_DIR LOG_FILE opp_options...: one run of Artery in Cmdenv, at most four hours
run_artery() {
    local scenario="$1" log="$2"
    shift 2
    (
        cd "$ARTERY_DIR" || exit 97
        timeout 14400 python3 tools/run_artery.py -l build/run-artery.ini -s "$scenario" -- \
            -u Cmdenv "$@" --debug-on-errors=false --cmdenv-express-mode=true
    ) > "$log" 2>&1
}

# the usual explanation of a failed run, from its log
run_hint() {
    local log="$1"
    if grep -q "NED type\|not found\|no such" "$log"; then
        echo "A module or a file was not found (the AoC library not loaded, or a file of the scenario missing)."
    elif grep -q "Connection refused\|TraCI" "$log"; then
        echo "Artery could not talk to SUMO. Check that 'sumo --version' works after 'source $ENV_FILE'."
    elif grep -q "Could not read option sim-time-limit" "$log"; then
        echo "AOC_SIM_TIME is not a valid time. Use a number with a unit, for example 60s."
    else
        echo "Paste the report in the chat."
    fi
}

# export_run RUN_DIR [aoc-export options...]: the logs of one run to parquet, one export at a time
export_run() {
    local dir="$1"
    shift
    if [ -f "$dir/cpm_tx.csv.gz" ] && [ ! -f "$dir/cpm_tx.csv" ]; then
        gunzip -k "$dir"/*.csv.gz 2>/dev/null || gunzip "$dir"/*.csv.gz
    fi
    [ -f "$dir/cpm_tx.csv" ] || return 3
    flock "$(dirname "$dir")/.export.lock" "$AOC_PYTHON" -m aoc.io.export "$dir" "$@" > "$dir/export.log" 2>&1 || return 1
    gzip -f "$dir"/*.csv 2>/dev/null
    return 0
}

# true when the export of a run ended with PASS
run_done() { grep -q '"result": "PASS"' "$1/parquet/export_summary.json" 2>/dev/null; }

# run_parallel FUNCTION ARG...: FUNCTION once per argument, AOC_JOBS at a time
run_parallel() {
    local fn="$1" running=0 arg
    shift
    for arg in "$@"; do
        "$fn" "$arg" &
        running=$((running + 1))
        sleep 1                      # two runs that start together could pick the same port for SUMO
        if [ "$running" -ge "$AOC_JOBS" ]; then wait -n 2>/dev/null || wait; running=$((running - 1)); fi
    done
    wait
}
