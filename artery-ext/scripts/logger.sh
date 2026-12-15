#!/usr/bin/env bash
# One run of the Artery example with the AoC logger, exported to parquet: the check of the logging chain. See --help.
TASK="logger"
TASK_FOLDER="a8"
# shellcheck source=lib.sh
. "$(dirname "$0")/lib.sh"

AOC_SIM_TIME="${AOC_SIM_TIME:-60s}"
AOC_SENSORS="${AOC_SENSORS:-aoc}"
EXAMPLE_DIR="$ARTERY_DIR/scenarios/artery"
CONFIG="envmod"

usage() {
    cat <<EOF
Usage: bash logger.sh [--export [RUN_DIR]]

Builds the AoC extension, runs the Artery example (config envmod) with the logger for AOC_SIM_TIME of simulated
time, and exports the logs to parquet.
  --export [RUN_DIR]  export a run folder again, no run (default: the run of the latest results)

Settings: AOC_SIM, AOC_JOBS, AOC_SIM_TIME (default 60s), AOC_SENSORS (aoc: 4 radars with line-of-sight check;
example: the sensors of the Artery example), AOC_NTFY_TOPIC. Results: \$AOC_SIM/a8/results/<date>.
EOF
}

case "$AOC_SENSORS" in
    aoc) SENSORS_TEXT="aoc (4 radars with line-of-sight check; no CAM sensor, no see-through sensor)" ;;
    example) SENSORS_TEXT="example (the sensors of the Artery example, with the CAM and see-through sensors)" ;;
    *) echo "AOC_SENSORS must be 'aoc' or 'example', not '$AOC_SENSORS'."; exit 2 ;;
esac

MODE="run"
EXPORT_DIR=""
case "${1:-}" in
    "") ;;
    --export) MODE="export"; EXPORT_DIR="${2:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
esac
SCENARIO_LINE="scenarios/artery, config $CONFIG, network AocWorld, sensors $SENSORS_TEXT, sim time $AOC_SIM_TIME"

if [ "$MODE" = "export" ]; then
    [ -n "$EXPORT_DIR" ] || EXPORT_DIR="$(ls -d "$TASK_DIR"/latest/aoc-* 2>/dev/null | head -n 1)"
    [ -n "$EXPORT_DIR" ] && [ -d "$EXPORT_DIR" ] || { echo "logger: give the folder aoc-<config>-<run> of a run."; exit 2; }
    check_python
    exec "$AOC_PYTHON" -m aoc.io.export "$EXPORT_DIR"
fi

say "Install folder: $AOC_SIM"
check_install cmake python3 sumo flock gzip
check_python
relay "$TAG START" "$TAG started $(date '+%H:%M:%S'): build the logger, run $AOC_SIM_TIME, export."

# ---- step 1: sources and build
build_sources

# ---- step 2: the services and the sensors of the example
copy_files "$EXAMPLE_DIR" "$EXT_SRC/config/services-cp.xml" "$EXT_SRC/config/sensors-aoc.xml" \
    || finish_fail "Cannot write the services and sensors to $EXAMPLE_DIR." "Check the rights of the Artery folder." "" ""
SENSOR_OPTS=()
[ "$AOC_SENSORS" = "aoc" ] && SENSOR_OPTS=('--*.node[*].environmentModel.sensors=xmldoc("sensors-aoc.xml")')

# ---- step 3: the run with the logger
RES="$TASK_DIR/results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RES" || finish_fail "Cannot create $RES." "Check the rights of $TASK_DIR." "" ""
SIMLOG="$RES/sim.log"
say "Running the example with the logger ($AOC_SIM_TIME of simulated time, sensors: $AOC_SENSORS). Log: $SIMLOG"
T0=$(date +%s)
run_artery scenarios/artery "$SIMLOG" -c "$CONFIG" "--sim-time-limit=$AOC_SIM_TIME" '--network=AocWorld' \
    '--*.node[*].middleware.services=xmldoc("services-cp.xml")' "${SENSOR_OPTS[@]}" \
    '--**.result-recording-modes=all' '--**.middleware.**.vector-recording=true' '--**.pos*.vector-recording=true' \
    '--**.ChannelLoad*.vector-recording=true' '--**.vector-recording=false' '--**.scalar-recording=true' \
    '--outputvectormanager-class=omnetpp::envir::cIndexedFileOutputVectorManager' "--result-dir=$RES"
RC=$?
if [ "$RC" -ne 0 ]; then
    step_done "simulation" "FAILED" "exit code $RC"
    HINT="Read $SIMLOG. "
    if grep -q "AocWorld" "$SIMLOG"; then HINT="${HINT}The network AocWorld was not found: the logger library is not loaded."
    else HINT="${HINT}$(run_hint "$SIMLOG")"; fi
    finish_fail "The simulation ended with exit code $RC." "$HINT" "$RES" "$(log_tail "$SIMLOG")"
fi
step_done "simulation" "OK" "$(fmt_dur $(( $(date +%s) - T0 )))"
RUN_DIR="$(ls -d "$RES"/aoc-* 2>/dev/null | head -n 1)"
[ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/cpm_tx.csv" ] \
    || finish_fail "The simulation ran but the logger wrote no file." "Paste the report in the chat." "$RES" "$(log_tail "$SIMLOG" 6)"

# ---- step 4: export and checks
say "Exporting to parquet."
T0=$(date +%s)
SUMMARY="$("$AOC_PYTHON" -m aoc.io.export "$RUN_DIR" 2>&1)"
ERC=$?
[ "$ERC" -eq 0 ] || { step_done "export" "FAILED" "exit code $ERC"; finish_fail "The export or one of its checks failed (exit code $ERC)." "Paste the report in the chat." "$RES" "$(printf '%s\n' "$SUMMARY" | tail -n 25 | cut -c1-300)"; }
step_done "export" "OK" "$(fmt_dur $(( $(date +%s) - T0 )))"
ln -sfn "$RES" "$TASK_DIR/latest"

EXTRA="where the files are:"$'\n'"  logger (CSV):  $RUN_DIR"$'\n'"  parquet:       $RUN_DIR/parquet"$'\n'"  main table:    $RUN_DIR/parquet/observations.parquet"
finish_pass "PASS" "$RES" "$SUMMARY" "$EXTRA" "Logs exported to parquet. Report: $REPORT"
