#!/usr/bin/env bash
# The grids of runs: the core grid, the control grid, its ablation and its fixed-period baseline. See --help.
TASK="grid"
TASK_FOLDER="d1"
# shellcheck source=lib.sh
. "$(dirname "$0")/lib.sh"

AOC_SIM_TIME="${AOC_SIM_TIME:-330s}"
AOC_RECEIVERS="${AOC_RECEIVERS:-8}"
GRID_DIR="$ARTERY_DIR/scenarios/aoc-grid"
GRID_SRC="$EXT_SRC/grid"
CONFIG="grid"
DESIGN="grid"
N_RUNS=432
N_SEEDS=12

usage() {
    cat <<EOF
Usage: bash grid.sh [DESIGN] [SELECTION]

Runs the runs of a design that are not done yet, exports each one as it ends and indexes the results folder.
Stop and start again at will: a run that is exported is never run twice.

DESIGN
  (none)            the core grid: 432 runs of 330 s (density x penetration x message config x 12 seeds)
  --control         the control grid: 240 runs (density x penetration x generation rule x load x 4 seeds)
  --control-abl     the sender-side ablation: 32 runs of the AoC rule with n = 2 once DCC limits the service
  --control-fixed   the fixed-period baseline: 48 runs (1 s moving, 4.5 s stopped) on the conditions of the control grid

SELECTION
  --runs 3,17-20    these run numbers only (aoc-grid --design DESIGN --list prints them)
  --seeds 0,1       the runs of these seeds in every cell
  --cell low 100 etsi   the 12 runs of one cell of the core grid
  --check [DIR]     export and index a results folder again, no run

One-off checks of the chain, 60 s each, in a dated folder:
  --quick           one run of the core grid (low, 100, etsi)
  --control-quick   the three generation rules etsi, etsi_abs and aoc, then the check of the rule
  --control-load    the four load levels 0, 12, 24 and 36 stations, then their busy ratio

Settings: AOC_SIM (install folder), AOC_JOBS (runs in parallel), AOC_SIM_TIME (default 330s),
AOC_RECEIVERS (other equipped cars exported, default 8), AOC_NTFY_TOPIC (report sent to ntfy.sh).
Results: \$AOC_SIM/grid/results/<design> (one fixed folder per design), progress in progress.txt there.
EOF
}

# "3,17-20,41" -> "3 17 18 19 20 41"
parse_runs() {
    local out="" part a b n
    IFS=',' read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ "$part" =~ ^[0-9]+$ ]]; then out="$out $part"
        elif [[ "$part" =~ ^([0-9]+)-([0-9]+)$ ]]; then a="${BASH_REMATCH[1]}"; b="${BASH_REMATCH[2]}"; out="$out $(seq -s ' ' "$a" "$b")"
        else echo "grid: bad run list element: $part" >&2; return 2; fi
    done
    for n in $out; do
        [ "$n" -lt "$N_RUNS" ] || { echo "grid: run $n does not exist, the runs are 0 to $((N_RUNS - 1))" >&2; return 2; }
    done
    echo "$out"
}

# the 12 runs of a cell of the core grid: run = ((d * 4 + p) * 3 + m) * 12 + seed
cell_runs() {
    local d p m base
    case "$1" in low) d=0 ;; medium) d=1 ;; high) d=2 ;; *) echo "grid: density must be low, medium or high" >&2; return 2 ;; esac
    case "$2" in 10) p=0 ;; 25) p=1 ;; 50) p=2 ;; 100) p=3 ;; *) echo "grid: penetration must be 10, 25, 50 or 100" >&2; return 2 ;; esac
    case "$3" in etsi) m=0 ;; 2hz) m=1 ;; 10hz) m=2 ;; *) echo "grid: message config must be etsi, 2hz or 10hz" >&2; return 2 ;; esac
    base=$(( ((d * 4 + p) * 3 + m) * 12 ))
    seq -s ' ' "$base" $((base + 11))
}

# the runs of the seeds $1 of every cell: run = cell * seeds_per_cell + seed
seed_runs() {
    local seeds s base out=""
    seeds="$(parse_runs "$1")" || return 2
    for s in $seeds; do
        [ "$s" -lt "$N_SEEDS" ] || { echo "grid: the seeds go from 0 to $((N_SEEDS - 1)) in this design" >&2; return 2; }
    done
    for base in $(seq 0 "$N_SEEDS" $((N_RUNS - 1))); do
        for s in $seeds; do out="$out $((base + s))"; done
    done
    echo "$out" | tr -s ' ' | sed 's/^ //'
}

is_grid() { case "$CONFIG" in grid|control|control_abl|control_fixed) return 0 ;; *) return 1 ;; esac; }

# ---- the options
case "${1:-}" in
    --control) DESIGN="control"; CONFIG="control"; N_RUNS=240; N_SEEDS=4; shift ;;
    --control-abl) DESIGN="control_abl"; CONFIG="control_abl"; N_RUNS=32; N_SEEDS=4; shift ;;
    --control-fixed) DESIGN="control_fixed"; CONFIG="control_fixed"; N_RUNS=48; N_SEEDS=4; shift ;;
esac
if [ "$DESIGN" != "grid" ]; then
    case "${1:-}" in
        --cell) echo "grid: --cell is for the core grid; give the run numbers with --runs"; exit 2 ;;
        --quick|--control-quick|--control-load) echo "grid: $1 does not go with --${DESIGN//_/-}"; exit 2 ;;
    esac
fi
MODE="run"
CHECK_DIR=""
case "${1:-}" in
    "") RUN_LIST="$(seq -s ' ' 0 $((N_RUNS - 1)))" ;;
    --quick) CONFIG="grid_quick"; RUN_LIST="0"; AOC_SIM_TIME="60s" ;;
    --control-quick) CONFIG="control_quick"; RUN_LIST="0 1 2"; AOC_SIM_TIME="60s" ;;
    --control-load) CONFIG="control_load"; RUN_LIST="0 1 2 3"; AOC_SIM_TIME="60s" ;;
    --runs) [ -n "${2:-}" ] || { echo "grid: --runs needs a list, for example 3,17-20,41"; exit 2; }; RUN_LIST="$(parse_runs "$2")" || exit 2 ;;
    --seeds) [ -n "${2:-}" ] || { echo "grid: --seeds needs a list, for example 0,1"; exit 2; }; RUN_LIST="$(seed_runs "$2")" || exit 2 ;;
    --cell) [ -n "${4:-}" ] || { echo "grid: --cell needs DENSITY PEN MSG, for example low 100 etsi"; exit 2; }; RUN_LIST="$(cell_runs "$2" "$3" "$4")" || exit 2 ;;
    --check) MODE="check"; CHECK_DIR="${2:-}"; RUN_LIST="" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
esac
N_ASKED="$(echo "$RUN_LIST" | wc -w)"
[[ "$AOC_RECEIVERS" =~ ^[0-9]+$ ]] || { echo "grid: AOC_RECEIVERS must be a whole number, not '$AOC_RECEIVERS'"; exit 2; }
[[ "$AOC_SIM_TIME" =~ ^[0-9]+(\.[0-9]+)?s$ ]] || { echo "grid: AOC_SIM_TIME must be a time like 330s, not '$AOC_SIM_TIME'"; exit 2; }
SCENARIO_LINE="scenarios/aoc-grid, config $CONFIG, sim time $AOC_SIM_TIME, receivers exported: the actors of the events + $AOC_RECEIVERS"

export_one() { run_done "$1" && return 0; export_run "$1" --receivers "auto:$AOC_RECEIVERS"; }

index_results() {
    "$AOC_PYTHON" -m aoc.analysis.grid "$1" --design "$DESIGN" --out "$1/d1_index.csv" --missing "$1/d1_missing.txt"
}

# ---- --check: export what the simulations left and index again
if [ "$MODE" = "check" ]; then
    [ -n "$CHECK_DIR" ] || CHECK_DIR="$TASK_DIR/results/$DESIGN"
    [ -d "$CHECK_DIR" ] || { echo "grid: give the results folder of the grid."; exit 2; }
    check_python
    n_exp=0
    for dir in "$CHECK_DIR"/aoc-*; do
        [ -d "$dir" ] || continue
        run_done "$dir" && continue
        n="${dir##*-}"
        grep -q "^$n 0 " "$CHECK_DIR/exit-codes.txt" 2>/dev/null || continue   # a run still writing its logs is left alone
        export_one "$dir" && n_exp=$((n_exp + 1))
    done
    [ "$n_exp" -gt 0 ] && echo "exported $n_exp run(s) that were not exported yet"
    index_results "$CHECK_DIR"
    exit $?
fi

say "Install folder: $AOC_SIM. Configuration: $CONFIG, $N_ASKED run(s) asked for, $AOC_SIM_TIME each."
check_install cmake python3 sumo netconvert polyconvert flock gzip
check_python
relay "$TAG START" "$TAG started $(date '+%H:%M:%S'): build, scenario, $N_ASKED run(s) of $AOC_SIM_TIME, export and index."

# ---- step 1: sources and build
build_sources

# ---- step 2: the scenario: the configuration, the road, the buildings, the services, the route files
T0=$(date +%s)
CHANGED=0
copy_files "$GRID_DIR" "$GRID_SRC/omnetpp.ini" "$EXT_SRC"/vru/vru.{nod,edg,con,poly.geo}.xml \
    "$EXT_SRC"/config/services-grid-{10,25,50,100}.xml "$EXT_SRC"/config/services-{control,load}.xml \
    "$EXT_SRC/config/sensors-vru.xml" || finish_fail "Cannot write the scenario to $GRID_DIR." "Check the rights of the Artery folder." "" ""
"$AOC_PYTHON" "$EXT_SRC/tools/make_grid_scenario.py" --out "$GRID_DIR" > /dev/null \
    || finish_fail "The route files of the grid could not be written." "Paste the report in the chat." "" ""
if [ "$CHANGED" = 1 ] || [ ! -f "$GRID_DIR/vru.net.xml" ] || [ ! -f "$GRID_DIR/vru.poly.xml" ]; then
    build_road "$GRID_DIR" vru --crossings.guess --no-turnarounds
    build_buildings "$GRID_DIR" vru
fi
N_CROSS="$(grep -c 'function="crossing"' "$GRID_DIR/vru.net.xml")"
N_POLY="$(grep -c '<poly ' "$GRID_DIR/vru.poly.xml")"
if [ "$N_CROSS" -lt 5 ] || [ "$N_POLY" -lt 6 ]; then
    step_done "scenario" "FAILED" "$N_CROSS crossings, $N_POLY buildings"
    finish_fail "The road has $N_CROSS crossings and $N_POLY buildings; 5 and 6 are expected." \
        "Read $LOG_DIR/netconvert.log and $LOG_DIR/polyconvert.log." "" ""
fi
step_done "scenario" "OK" "road with $N_CROSS crossings and $N_POLY buildings in scenarios/aoc-grid"

# ---- step 3: the runs, several at a time, each exported as soon as it ends
if is_grid; then RES="$TASK_DIR/results/$CONFIG"; else RES="$TASK_DIR/results/$(date +%Y%m%d-%H%M%S)-$CONFIG"; fi
mkdir -p "$RES" || finish_fail "Cannot create $RES." "Check the rights of $TASK_DIR." "" ""
exec 9>"$RES/.run.lock"
flock -n 9 || finish_fail "Another grid.sh is running on $RES." "Wait for it, or stop it, then start again." "$RES" ""
TODO=""
N_SKIPPED=0
for n in $RUN_LIST; do
    if run_done "$RES/aoc-$CONFIG-$n"; then N_SKIPPED=$((N_SKIPPED + 1)); else TODO="$TODO $n"; fi
done
N_TODO="$(echo "$TODO" | wc -w)"
say "Running $N_TODO run(s) of $AOC_SIM_TIME ($N_SKIPPED already done), $AOC_JOBS at a time. Logs: $RES/run-N.log, progress: $RES/progress.txt"
T0=$(date +%s)
n_done_asked() { local k=0 m; for m in $RUN_LIST; do run_done "$RES/aoc-$CONFIG-$m" && k=$((k + 1)); done; echo "$k"; }
one_run() {
    local n="$1" t0 rc erc="-"
    t0=$(date +%s)
    rm -rf "$RES/aoc-$CONFIG-$n"
    run_artery scenarios/aoc-grid "$RES/run-$n.log" -c "$CONFIG" -r "$n" "--sim-time-limit=$AOC_SIM_TIME" "--result-dir=$RES"
    rc=$?
    if [ "$rc" -eq 0 ]; then export_one "$RES/aoc-$CONFIG-$n"; erc=$?; fi
    echo "$n $rc $erc" >> "$RES/exit-codes.txt"
    printf '%s run %s: simulation %s, export %s, %s\n' "$(date +%H:%M:%S)" "$n" "$rc" "$erc" \
        "$(fmt_dur $(( $(date +%s) - t0 )))" >> "$RES/progress.txt"
    if [ "$rc" -eq 0 ] && [ "$erc" -eq 0 ]; then
        say "run $n done in $(fmt_dur $(( $(date +%s) - t0 ))); done: $(n_done_asked) of $N_ASKED asked for"
    else
        warn "run $n failed (simulation $rc, export $erc); see $RES/run-$n.log"
    fi
}
touch "$RES/exit-codes.txt" "$RES/progress.txt"
# shellcheck disable=SC2086
run_parallel one_run $TODO
FAILED_RUNS=""
for n in $TODO; do
    line="$(grep "^$n " "$RES/exit-codes.txt" | tail -n 1)"
    [ -n "$line" ] || { FAILED_RUNS="$FAILED_RUNS $n"; continue; }
    # shellcheck disable=SC2086
    set -- $line
    if [ "$2" != 0 ] || [ "$3" != 0 ]; then FAILED_RUNS="$FAILED_RUNS $n"; fi
done
N_FAILED="$(echo "$FAILED_RUNS" | wc -w)"
if [ "$N_FAILED" -gt 0 ]; then
    step_done "simulation" "FAILED" "$N_FAILED of $N_TODO run(s):$FAILED_RUNS"
else
    step_done "simulation" "OK" "$N_TODO run(s) in $(fmt_dur $(( $(date +%s) - T0 ))), $N_SKIPPED skipped (done before)"
fi

# ---- step 4: the index of the grid, or the summary of the one-off check
T0=$(date +%s)
IRC=0
if is_grid; then
    say "Indexing the results."
    SUMMARY="$(index_results "$RES" 2>&1)"
    IRC=$?
    printf '%s\n' "$SUMMARY" | grep -q '^grid: ' \
        || { step_done "index" "FAILED" "the index did not run"; finish_fail "The index of the results did not run." "Paste the report in the chat." "$RES" "$SUMMARY"; }
    step_done "index" "OK" "$(fmt_dur $(( $(date +%s) - T0 )))"
elif [ "$CONFIG" = "control_load" ]; then
    SUMMARY="$("$AOC_PYTHON" -m aoc.analysis.runsummary "$RES" --load-levels "$CONFIG" --ini "$GRID_DIR/omnetpp.ini" 2>&1)"
    step_done "summary" "OK" "load levels"
elif [ "$CONFIG" = "control_quick" ]; then
    # the AoC run (2) against the two ETSI runs (0, 1); every car is a station, so every object counts
    SUMMARY="$("$AOC_PYTHON" -m aoc.analysis.rulecheck "$RES/aoc-$CONFIG-2" --against "$RES/aoc-$CONFIG-0" --warmup 10 \
                   --objects all --out "$RES/rulecheck_vs_etsi" 2>&1
               echo
               "$AOC_PYTHON" -m aoc.analysis.rulecheck "$RES/aoc-$CONFIG-2" --against "$RES/aoc-$CONFIG-1" --warmup 10 \
                   --objects all --out "$RES/rulecheck_vs_etsi_abs" 2>&1 | tail -n 4)"
    step_done "summary" "OK" "rule check"
else
    SUMMARY="$("$AOC_PYTHON" -m aoc.analysis.runsummary "$RES/aoc-$CONFIG-0" 2>&1)"
    step_done "summary" "OK" "quick run"
fi
ln -sfn "$RES" "$TASK_DIR/latest"

EXTRA="where the files are:"$'\n'"  results:       $RES  (also $TASK_DIR/latest)"$'\n'"  one run:       $RES/aoc-$CONFIG-N/parquet (the CSV logs packed as .csv.gz)"
is_grid && EXTRA="$EXTRA"$'\n'"  index:         $RES/d1_index.csv, missing runs in $RES/d1_missing.txt, progress in $RES/progress.txt"
if [ "$N_FAILED" -gt 0 ]; then
    FIRST="$(echo "$FAILED_RUNS" | awk '{print $1}')"
    finish_fail "$N_FAILED run(s) ended with an error or did not export." \
        "Read $RES/run-$FIRST.log and $RES/aoc-$CONFIG-$FIRST/export.log. $(run_hint "$RES/run-$FIRST.log") Start the script again: it runs the failed runs only." \
        "$RES" "$SUMMARY"$'\n'"log excerpt of run $FIRST:"$'\n'"$(log_tail "$RES/run-$FIRST.log")"
fi
VERDICT="PASS"
is_grid && [ "$IRC" -ne 0 ] && VERDICT="PASS (this sitting; the grid is not complete yet)"
finish_pass "$VERDICT" "$RES" "$SUMMARY" "$EXTRA" "The runs asked for are done and exported. Report: $REPORT"
