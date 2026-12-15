#!/usr/bin/env bash
# The occluded-VRU runs: a pedestrian hidden from the ego car, seen by one to three helpers. See --help.
TASK="vru"
TASK_FOLDER="c5"
# shellcheck source=lib.sh
. "$(dirname "$0")/lib.sh"

AOC_SIM_TIME="${AOC_SIM_TIME:-60s}"
VRU_DIR="$ARTERY_DIR/scenarios/aoc-vru"
CONFIG="vru"
N_RUNS=6

usage() {
    cat <<EOF
Usage: bash vru.sh [--quick | --check [DIR]]

Runs the six occluded-VRU runs (1, 2 or 3 helpers x 2 seeds, 60 s each), exports them and checks that the
occlusion event is in the logs of each one.
  --quick        one run of 45 s, to check the chain
  --check [DIR]  export and check a results folder again, no run (default: the latest)

Settings: AOC_SIM, AOC_JOBS, AOC_SIM_TIME (default 60s), AOC_NTFY_TOPIC. Results: \$AOC_SIM/c5/results/<date>-vru.
EOF
}

MODE="run"
CHECK_DIR=""
case "${1:-}" in
    "") ;;
    --quick) CONFIG="vru_quick"; N_RUNS=1; AOC_SIM_TIME="45s" ;;
    --check) MODE="check"; CHECK_DIR="${2:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
esac
SCENARIO_LINE="scenarios/aoc-vru, config $CONFIG, sim time $AOC_SIM_TIME"

# export every run of a results folder and check the event in each one; prints the check and returns its code
export_and_check() {
    local res="$1" dir n=0 failed=0 pilot_opt=()
    for dir in "$res"/aoc-*; do
        [ -d "$dir" ] || continue
        n=$((n + 1))
        export_run "$dir" || { failed=$((failed + 1)); say "export FAILED for $(basename "$dir"): $(tail -n 3 "$dir/export.log" | cut -c1-200 | tr '\n' ' ')"; }
    done
    [ "$n" -gt 0 ] || { echo "no run folder aoc-* in $res"; return 3; }
    [ "$failed" -eq 0 ] || { echo "$failed of $n exports failed"; return 3; }
    [ "$n" -ge 6 ] && pilot_opt=(--pilot)
    "$AOC_PYTHON" -m aoc.analysis.vru "$res" "${pilot_opt[@]}" --out "$res/c5_vru.csv"
}

if [ "$MODE" = "check" ]; then
    [ -n "$CHECK_DIR" ] || CHECK_DIR="$(readlink -f "$TASK_DIR/latest" 2>/dev/null)"
    [ -n "$CHECK_DIR" ] && [ -d "$CHECK_DIR" ] || { echo "vru: give the results folder of a run of this script."; exit 2; }
    check_python
    export_and_check "$CHECK_DIR"
    exit $?
fi

say "Install folder: $AOC_SIM. Configuration: $CONFIG ($N_RUNS run(s) of $AOC_SIM_TIME)."
check_install cmake python3 sumo netconvert polyconvert flock gzip
check_python
relay "$TAG START" "$TAG started $(date '+%H:%M:%S'): build, scenario, $N_RUNS run(s) of $AOC_SIM_TIME, export and check."

# ---- step 1: sources and build
build_sources

# ---- step 2: the scenario, its road and its buildings
CHANGED=0
copy_files "$VRU_DIR" "$EXT_SRC"/vru/* "$EXT_SRC"/config/services-vru{1,2,3}.xml "$EXT_SRC/config/sensors-vru.xml" \
    || finish_fail "Cannot write the scenario to $VRU_DIR." "Check the rights of the Artery folder." "" ""
if [ "$CHANGED" = 1 ] || [ ! -f "$VRU_DIR/vru.net.xml" ] || [ ! -f "$VRU_DIR/vru.poly.xml" ]; then
    build_road "$VRU_DIR" vru --crossings.guess
    build_buildings "$VRU_DIR" vru
fi
N_CROSS="$(grep -c 'function="crossing"' "$VRU_DIR/vru.net.xml")"
N_POLY="$(grep -c '<poly ' "$VRU_DIR/vru.poly.xml")"
if [ "$N_CROSS" -lt 5 ] || [ "$N_POLY" -lt 6 ]; then
    step_done "scenario" "FAILED" "$N_CROSS crossings, $N_POLY buildings"
    finish_fail "The road has $N_CROSS crossings and $N_POLY buildings; 5 and 6 are expected." \
        "Read $LOG_DIR/netconvert.log and $LOG_DIR/polyconvert.log." "" ""
fi
step_done "scenario" "OK" "road with $N_CROSS crossings and $N_POLY buildings in scenarios/aoc-vru"

# ---- step 3: the runs
RES="$TASK_DIR/results/$(date +%Y%m%d-%H%M%S)-$CONFIG"
mkdir -p "$RES" || finish_fail "Cannot create $RES." "Check the rights of $TASK_DIR." "" ""
say "Running $N_RUNS run(s) of $AOC_SIM_TIME, $AOC_JOBS at a time. Logs: $RES/run-N.log"
T0=$(date +%s)
one_run() {
    run_artery scenarios/aoc-vru "$RES/run-$1.log" -c "$CONFIG" -r "$1" "--sim-time-limit=$AOC_SIM_TIME" "--result-dir=$RES"
    echo "$1 $?" >> "$RES/exit-codes.txt"
}
: > "$RES/exit-codes.txt"
# shellcheck disable=SC2046
run_parallel one_run $(seq 0 $((N_RUNS - 1)))
FAILED_RUNS="$(awk '$2 != 0 {print $1}' "$RES/exit-codes.txt" | sort -n | tr '\n' ' ')"
if [ -n "$FAILED_RUNS" ]; then
    FIRST="$(echo "$FAILED_RUNS" | awk '{print $1}')"
    step_done "simulation" "FAILED" "runs $FAILED_RUNS"
    finish_fail "$(echo "$FAILED_RUNS" | wc -w) run(s) ended with an error." "Read $RES/run-$FIRST.log. $(run_hint "$RES/run-$FIRST.log")" \
        "$RES" "$(log_tail "$RES/run-$FIRST.log")"
fi
N_DONE="$(ls -d "$RES"/aoc-* 2>/dev/null | wc -l)"
[ "$N_DONE" -ge "$N_RUNS" ] || finish_fail "The simulations ran but only $N_DONE of $N_RUNS wrote logs." "Paste the report in the chat." "$RES" "$(log_tail "$RES/run-0.log" 6)"
step_done "simulation" "OK" "$N_DONE runs in $(fmt_dur $(( $(date +%s) - T0 )))"

# ---- step 4: export and check
say "Exporting $N_DONE run(s) to parquet and checking the event in each one."
T0=$(date +%s)
SUMMARY="$(export_and_check "$RES" 2>&1)"
ERC=$?
[ "$ERC" -eq 0 ] || { step_done "export+check" "FAILED" "exit code $ERC"; finish_fail "The export or the check failed (exit code $ERC)." "Paste the report in the chat." "$RES" "$(printf '%s\n' "$SUMMARY" | tail -n 30 | cut -c1-300)"; }
step_done "export+check" "OK" "$(fmt_dur $(( $(date +%s) - T0 )))"
ln -sfn "$RES" "$TASK_DIR/latest"

EXTRA="where the files are:"$'\n'"  results:       $RES  (also $TASK_DIR/latest)"$'\n'"  one run:       $RES/aoc-$CONFIG-N/parquet"$'\n'"  event table:   $RES/c5_vru.csv"
finish_pass "PASS" "$RES" "$SUMMARY" "$EXTRA" "The occluded-VRU runs are exported and checked. Report: $REPORT"
