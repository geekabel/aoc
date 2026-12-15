#!/usr/bin/env bash
# The collective perception service of Artery on its example scenario, with its CPM logs exported. See --help.
TASK="demo"
TASK_FOLDER="a7"
# shellcheck source=lib.sh
. "$(dirname "$0")/lib.sh"

AOC_SIM_TIME="${AOC_SIM_TIME:-60s}"
EXAMPLE_DIR="$ARTERY_DIR/scenarios/artery"
TOOL="$EXT_SRC/tools/a7_cpm_logs.py"
CONFIG="envmod"

usage() {
    cat <<EOF
Usage: bash cp_demo.sh [--gui | --analyze [DIR]]

Runs the Artery example (config envmod) with the CP service of Artery for AOC_SIM_TIME of simulated time and
exports its CPM logs (cpm_tx.csv, cpm_rx.csv, cpm_links.csv). No AoC extension involved.
  --gui            the same simulation in a window (Qtenv), to watch it
  --analyze [DIR]  export the logs of a results folder again, no run (default: the latest)

Settings: AOC_SIM, AOC_SIM_TIME (default 60s), AOC_NTFY_TOPIC. Results: \$AOC_SIM/a7/results/<date>.
EOF
}

MODE="run"
ANALYZE_DIR=""
case "${1:-}" in
    "") ;;
    --gui) MODE="gui" ;;
    --analyze) MODE="analyze"; ANALYZE_DIR="${2:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
esac
SCENARIO_LINE="scenarios/artery, config $CONFIG, CP service = artery.envmod.service.CpService, sim time $AOC_SIM_TIME"

if [ "$MODE" = "analyze" ]; then
    [ -n "$ANALYZE_DIR" ] || ANALYZE_DIR="$TASK_DIR/latest"
    [ -e "$ANALYZE_DIR" ] || { echo "demo: $ANALYZE_DIR does not exist."; exit 2; }
    exec python3 "$TOOL" "$ANALYZE_DIR"
fi

# the options that switch the CP service on and record its logs, and only them (recording everything is 100 times larger)
opp_options() {
    printf '%s\n' "-c" "$CONFIG" "--sim-time-limit=$AOC_SIM_TIME" \
        '--*.node[*].middleware.services=xmldoc("services-cp.xml")' \
        '--**.result-recording-modes=all' '--**.middleware.**.vector-recording=true' '--**.pos*.vector-recording=true' \
        '--**.ChannelLoad*.vector-recording=true' '--**.vector-recording=false' '--**.scalar-recording=true' \
        '--outputvectormanager-class=omnetpp::envir::cIndexedFileOutputVectorManager' "--result-dir=$1"
}

say "Install folder: $AOC_SIM"
check_install python3 sumo
copy_files "$EXAMPLE_DIR" "$EXT_SRC/config/services-cp.xml" \
    || finish_fail "Cannot write the services file to $EXAMPLE_DIR." "Check the rights of the Artery folder." "" ""

if [ "$MODE" = "gui" ]; then
    if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
        echo "demo: no display found. Open a terminal on the desktop of the workstation (not a plain SSH session)."
        exit 2
    fi
    RES="$TASK_DIR/results-gui"
    mkdir -p "$RES"
    mapfile -t OPTS < <(opp_options "$RES")
    say "Opening Qtenv. Press Run (F5) or Fast (F6). Close the window to stop."
    say "In the object tree, open World > node[0] > middleware > CP to see the CP service of one vehicle."
    cd "$ARTERY_DIR" || exit 2
    exec python3 tools/run_artery.py -l build/run-artery.ini -s scenarios/artery -- -u Qtenv "${OPTS[@]}"
fi

RES="$TASK_DIR/results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RES" || finish_fail "Cannot create $RES." "Check the rights of $TASK_DIR." "" ""
SIMLOG="$RES/sim.log"
mapfile -t OPTS < <(opp_options "$RES")
relay "$TAG START" "$TAG started $(date '+%H:%M:%S'). Simulated time $AOC_SIM_TIME."
say "Running the simulation without window ($AOC_SIM_TIME of simulated time). Log: $SIMLOG"
T0=$(date +%s)
run_artery scenarios/artery "$SIMLOG" "${OPTS[@]}"
RC=$?
DURATION="$(fmt_dur $(( $(date +%s) - T0 )))"
if [ "$RC" -ne 0 ]; then
    HINT="Read $SIMLOG. "
    if grep -qi "cannot open shared object file\|error while loading shared libraries" "$SIMLOG"; then HINT="${HINT}A library is missing. Run: bash install.sh --verify"
    elif grep -q "services-cp.xml" "$SIMLOG"; then HINT="${HINT}The services file was not found or not accepted."
    elif [ "$RC" -eq 124 ]; then HINT="${HINT}The run was stopped after four hours. Use a shorter AOC_SIM_TIME."
    else HINT="${HINT}$(run_hint "$SIMLOG")"; fi
    finish_fail "The simulation ended with exit code $RC after $DURATION." "$HINT" "$RES" "$(log_tail "$SIMLOG" 12)"
fi
step_done "simulation" "OK" "$DURATION"
say "Simulation done in $DURATION. Exporting the CPM logs."

SUMMARY="$(python3 "$TOOL" "$RES" --out "$RES" 2>&1)"
ARC=$?
[ "$ARC" -eq 0 ] || finish_fail "The simulation ran, but the CPM logs are missing or not consistent (export exit code $ARC)." "Paste the report in the chat." "$RES" "$SUMMARY"
step_done "export" "OK" "cpm_tx.csv, cpm_rx.csv, cpm_links.csv"
ln -sfn "$RES" "$TASK_DIR/latest"

SUMO_VEH="$(grep -h -A3 '^Vehicles:' "$RES"/sumo-*.log 2>/dev/null | sed -n 's/^ *Inserted: *//p' | head -n 1)"
EXTRA="sumo vehicles inserted: ${SUMO_VEH:-unknown}"$'\n'"where the logs are:"$'\n'"  raw:    $RES/$(basename "$(ls "$RES"/*.vec | head -n 1)")"$'\n'"  export: $RES/cpm_tx.csv, cpm_rx.csv, cpm_links.csv"
finish_pass "PASS" "$RES" "$SUMMARY" "$EXTRA" "CPM logs exported. Report: $REPORT"
say "To watch the same simulation in a window:  bash $0 --gui"
