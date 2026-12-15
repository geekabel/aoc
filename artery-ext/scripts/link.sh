#!/usr/bin/env bash
# The single-link runs: one sender, one receiver, a period and a loss per run. See --help.
TASK="link"
TASK_FOLDER="c1"
# shellcheck source=lib.sh
. "$(dirname "$0")/lib.sh"

AOC_SIM_TIME="${AOC_SIM_TIME:-330s}"
LINK_DIR="$ARTERY_DIR/scenarios/aoc-link"
CONFIG="link"
N_RUNS=16

usage() {
    cat <<EOF
Usage: bash link.sh [--quick | --check [DIR]]

Runs the 16 single-link runs (4 periods x 4 loss rates, 330 s each), exports them and checks each one against
its period and its loss.
  --quick        one run of 30 s, to check the chain
  --check [DIR]  export and check a results folder again, no run (default: the latest)

Settings: AOC_SIM, AOC_JOBS, AOC_SIM_TIME (default 330s), AOC_NTFY_TOPIC. Results: \$AOC_SIM/c1/results/<date>-link.
EOF
}

MODE="run"
CHECK_DIR=""
case "${1:-}" in
    "") ;;
    --quick) CONFIG="link_quick"; N_RUNS=1; AOC_SIM_TIME="30s" ;;
    --check) MODE="check"; CHECK_DIR="${2:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
esac
SCENARIO_LINE="scenarios/aoc-link, config $CONFIG, sim time $AOC_SIM_TIME"

# export every run of a results folder and check them; prints the check and returns its code
export_and_check() {
    local res="$1" dir n=0 failed=0 grid_opt=()
    for dir in "$res"/aoc-*; do
        [ -d "$dir" ] || continue
        n=$((n + 1))
        export_run "$dir" || { failed=$((failed + 1)); say "export FAILED for $(basename "$dir"): $(tail -n 3 "$dir/export.log" | cut -c1-200 | tr '\n' ' ')"; }
    done
    [ "$n" -gt 0 ] || { echo "no run folder aoc-* in $res"; return 3; }
    [ "$failed" -eq 0 ] || { echo "$failed of $n exports failed"; return 3; }
    [ "$n" -ge 16 ] && grid_opt=(--grid)
    "$AOC_PYTHON" -m aoc.analysis.link "$res" "${grid_opt[@]}" --single-link --out "$res/c1_grid.csv"
}

if [ "$MODE" = "check" ]; then
    [ -n "$CHECK_DIR" ] || CHECK_DIR="$(readlink -f "$TASK_DIR/latest" 2>/dev/null)"
    [ -n "$CHECK_DIR" ] && [ -d "$CHECK_DIR" ] || { echo "link: give the results folder of a run of this script."; exit 2; }
    check_python
    export_and_check "$CHECK_DIR"
    exit $?
fi

say "Install folder: $AOC_SIM. Configuration: $CONFIG ($N_RUNS run(s) of $AOC_SIM_TIME)."
check_install cmake python3 sumo netconvert flock gzip
check_python
relay "$TAG START" "$TAG started $(date '+%H:%M:%S'): build, scenario, $N_RUNS run(s) of $AOC_SIM_TIME, export and check."

# ---- step 1: sources and build
build_sources

# ---- step 2: the scenario and its road
CHANGED=0
copy_files "$LINK_DIR" "$EXT_SRC"/link/* "$EXT_SRC/config/services-link.xml" "$EXT_SRC/config/sensors-aoc.xml" \
    || finish_fail "Cannot write the scenario to $LINK_DIR." "Check the rights of the Artery folder." "" ""
if [ "$CHANGED" = 1 ] || [ ! -f "$LINK_DIR/link.net.xml" ]; then build_road "$LINK_DIR" link; fi
ROAD_LENGTH="$(grep -o 'length="[0-9.]*"' "$LINK_DIR/link.net.xml" | head -n 1 | cut -d'"' -f2)"
step_done "scenario" "OK" "road of ${ROAD_LENGTH:-?} m in scenarios/aoc-link"

# ---- step 3: the runs
RES="$TASK_DIR/results/$(date +%Y%m%d-%H%M%S)-$CONFIG"
mkdir -p "$RES" || finish_fail "Cannot create $RES." "Check the rights of $TASK_DIR." "" ""
say "Running $N_RUNS run(s) of $AOC_SIM_TIME, $AOC_JOBS at a time. Logs: $RES/run-N.log"
T0=$(date +%s)
one_run() {
    run_artery scenarios/aoc-link "$RES/run-$1.log" -c "$CONFIG" -r "$1" "--sim-time-limit=$AOC_SIM_TIME" "--result-dir=$RES"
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
say "Exporting $N_DONE run(s) to parquet and checking them."
T0=$(date +%s)
SUMMARY="$(export_and_check "$RES" 2>&1)"
ERC=$?
[ "$ERC" -eq 0 ] || { step_done "export+check" "FAILED" "exit code $ERC"; finish_fail "The export or the check failed (exit code $ERC)." "Paste the report in the chat." "$RES" "$(printf '%s\n' "$SUMMARY" | tail -n 30 | cut -c1-300)"; }
step_done "export+check" "OK" "$(fmt_dur $(( $(date +%s) - T0 )))"
ln -sfn "$RES" "$TASK_DIR/latest"

EXTRA="where the files are:"$'\n'"  results:       $RES  (also $TASK_DIR/latest)"$'\n'"  one run:       $RES/aoc-$CONFIG-N/parquet"$'\n'"  grid table:    $RES/c1_grid.csv"
finish_pass "PASS" "$RES" "$SUMMARY" "$EXTRA" "The single-link runs are exported and checked. Report: $REPORT"
