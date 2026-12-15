# Artery side

Everything that runs with the network simulator: the extension (the logger, the CP service with the AoC rule, the
load source), the scenarios, the configuration files and the scripts for the workstation.

Versions used: OMNeT++ 5.7.1, SUMO 1.21.0, Artery commit e0ddd8c (2026-07-30), on Ubuntu 22.04.
The installation lives in `~/aoc-sim`. Before a manual run, load its settings with `source ~/aoc-sim/env.sh`.

## Folders

| Folder | Content |
| --- | --- |
| `aoc/` | The logger (`AocLogger`), the network `AocWorld` that contains it, `AocCpService`: the CP service of Artery with the AoC generation rule and a controlled loss of received CPMs, `cpservice-protected.patch`, the change of `CpService.h` the rule needs, and `AocLoadService`, a source of channel load |
| `config/` | `services-cp.xml` (CAM and CPM services), `services-link.xml` (CAM and the lossy CP service), `services-vru1/2/3.xml` (CAM and CPM, the CP service off on some helpers), `services-grid-10/25/50/100.xml` (CAM and CPM on a share of the cars, the grid of D1), `services-control.xml` (CA and the CP service of the extension on the cars with V2X, by name: the control grid of E1 and E2), `services-load.xml` (the load source alone, for the load stations of E2), `sensors-aoc.xml` (the radars of the first AoC runs) and `sensors-vru.xml` (camera, radar and lidar) |
| `link/` | The single-link validation scenario: the road (SUMO), the three cars, the OMNeT++ configuration with the grid T x p |
| `vru/` | The occluded-VRU scenario: the intersection, the buildings, the alley, the seven actors, the OMNeT++ configuration. The road files are written by `tools/make_vru_scenario.py` |
| `grid/` | The core grid: the road of C5 with background traffic at three densities and the event three times per run, the OMNeT++ configuration with the factors density x penetration x message config x 12 seeds; and the control grid (`control_*`: the cars with V2X drawn in the route file, the factors density x penetration x generation rule x channel load x 4 seeds). The route files are written by `tools/make_grid_scenario.py` |
| `scripts/` | The scripts to run on the workstation: `lib.sh` (the shared functions) and one script per task |
| `tools/` | `make_vru_scenario.py` writes the road of the VRU scenario, `make_grid_scenario.py` the traffic of the grid, `a7_cpm_logs.py` reads the CPM logs of the Artery example |

## The scripts

The scripts run from a clone of this repository on the workstation: they read the sources, the scenarios and the
configuration files here and copy them into Artery, and they run the Python commands of the package in its venv.
Set up once:

```bash
cd ~/aoc && python3 -m venv .venv && source .venv/bin/activate && make install
```

Each script prints a report with PASS or FAIL. `bash SCRIPT --help` gives its options.

| Script | What it does | Time |
| --- | --- | --- |
| `scripts/install.sh` | Installs OMNeT++, SUMO and Artery for one user, then runs three test simulations | about 1 hour |
| `scripts/cp_demo.sh` | Runs the Artery example with the CP service of Artery and exports the CPM logs to CSV | 1 minute |
| `scripts/logger.sh` | Adds the AoC extension to Artery, runs the example with the logger, exports the logs to parquet | a few minutes the first time |
| `scripts/link.sh` | Runs the single-link scenario (16 runs), exports them, checks the period and the loss of each one | 15 to 40 minutes; `--quick` for one run of 30 s |
| `scripts/vru.sh` | Runs the occluded-VRU pilot (1, 2, 3 helpers x 2 seeds, 6 runs of 60 s), exports the runs, checks that the occlusion event is in the logs of each one | a few minutes; `--quick` for one run of 45 s |
| `scripts/grid.sh` | Runs the core grid (432 runs of 330 s) in one fixed results folder, exports each run as it ends, packs its logs, indexes what is done; stop and start again at will. `--control` the control grid (240 runs), `--control-abl` the sender-side ablation (32 runs), `--control-fixed` the fixed-period baseline (48 runs); `--runs`, `--seeds`, `--cell` for a part; `--check` to index again; `--quick`, `--control-quick` and `--control-load` for one-off checks of 60 s | hours to a day |

Settings are environment variables written in front of the command: `AOC_SIM` (the install folder, default
`~/aoc-sim`), `AOC_PYTHON` (the Python of the venv, default `<repo>/.venv/bin/python`), `AOC_JOBS` (runs in
parallel), `AOC_SIM_TIME`, `AOC_NTFY_TOPIC` (the report sent to ntfy.sh). For example:

```bash
AOC_SIM_TIME=120s bash scripts/logger.sh      # simulate 120 s (default 60 s)
AOC_JOBS=4 bash scripts/grid.sh --control     # four runs at a time
```

The results of each task go to `~/aoc-sim/<task folder>/results/`: `a7` (demo), `a8` (logger), `c1` (link), `c5`
(VRU), `d1` (grids); the folder of a grid is fixed (`d1/results/control`, say), the others are dated.

## The logger

`AocLogger` only listens. It subscribes to four signals at the top of the network and writes CSV files.
It does not change `CpService` or any other module.

| Signal | File written | One row is |
| --- | --- | --- |
| `CpmSent` | `cpm_tx.csv`, `cpm_obj.csv` | one CPM sent, one object of this CPM |
| `CpmReceived` | `cpm_rx.csv` | one CPM received |
| `EnvironmentModel.refresh` | `truth.csv`, `local.csv` | the true state of one object, one detection by one sensor |
| `ChannelLoad` | `cbr.csv` | one channel load value of one vehicle |
| `CpmDropped` | `cpm_drop.csv` | one CPM dropped on purpose by `AocCpService` |

The files go to `<result folder>/aoc-<config name>-<run number>/`. Two more files describe the run: `nodes.csv` and `run.csv`.

To use the logger in a scenario that is based on the environment model, set `network = AocWorld`
in its `omnetpp.ini`, or pass `--network=AocWorld` on the command line.

## The CP service of the extension

`AocCpService` extends `CpService` with two things.

**The AoC generation rule** `generationRule = "aoc"`). The rule of Step 4 of the theory note: each
perceived object is sent with the period `T = (age limit - delay) / n`, where the age limit is the age at which the
reliability `alpha(age) = 1 - exp(-eps^2 / (2 (sigmaX^2 + sigmaV^2 age^2 + q age^3 / 3)))` of the object's class
falls to the target. The rule runs at every generation step of the service (every `minInterval`, or the DCC
interval with `withDccRestriction`): an object goes into the CPM of this step when its last report would be older
than `T` at the next step; a newly seen object goes in at once; an object slower than `stoppedSpeed` takes the curve
of a parked vehicle; the period never exceeds `maxPeriod` (the receivers forget an object after their hold). A CPM
is sent only when an object or the sensor information is due, and at least every `maxInterval`. The parameters
(`targetAlpha`, `tolerance`, `delayEstimate`, `repeats`, `sigmaX`, `sigmaV`, `qByClass`, `stoppedSpeed`, `qStopped`,
`sigmaXStopped`, `sigmaVStopped`, `maxPeriod`, `deviationFraction`, `emptyCpm`) are in `aoc/AocCpService.ned`, with the
fitted q of D3 by default. With `generationRule = "etsi"` the service is `CpService`; with `"etsi_abs"` it applies
the rules of ETSI with the position change of an object taken on its absolute position (`CpService` takes it on the
position relative to the sender, so a moving sender sends every stopped object it sees at every step). See
`docs/generation_rule.md`.

The rule overrides three methods of `CpService` that are private in Artery, and reads its members.
`aoc/cpservice-protected.patch` makes the three virtual and the private section of `src/artery/envmod/service/CpService.h`
protected (a change of access only, no change of behaviour); the scripts apply it once and build `libartery_envmod.so`
again.

**The load source** `AocLoadService`). Every station that runs it broadcasts packets of `size` bytes
(300) at `rate` packets per second (0: nothing), single hop, DP3, through the same stack as the CAMs and the CPMs,
so the DCC of the station throttles them too. The packets carry nothing; the receivers count and drop them. The
first packet goes out at a random time in the first period, the following ones every period with a jitter of
`jitterShare` (10 %), so the stations stay apart. It stands for the other applications and the other stations
that load the channel: the control grid runs it on 0, 12 or 36 static load stations around the junction, at 25
packets per second each, without DCC (the equipped cars cannot load the channel themselves: their DCC holds them).

**The controlled loss**. Each received CPM is dropped with probability `dropProbability` before the
service reads it, with the random number generator of the module (a seed set gives the same drops), and the signal
`CpmDropped` is emitted. With `dropProbability = 0` nothing is dropped. The single-link scenario (`link/omnetpp.ini`)
uses it with a fixed period (`minInterval = maxInterval = T`, `withDccRestriction = false`) and every perceived
object in every CPM (`objectInclusionConfig = 0`). See `docs/link.md`.

How the scripts (`lib.sh`, function `build_sources`) install the sources:

1. They copy `aoc/` to `artery/scenarios/aoc`.
2. They add one block at the end of `artery/scenarios/CMakeLists.txt`. The original file is kept as `CMakeLists.txt.aoc-backup`.
3. They apply `cpservice-protected.patch` to `CpService.h` (the original is kept as `CpService.h.aoc-backup`).
4. They build the library `libartery_aoc.so`, and `libartery_envmod.so` again after the patch. The rest of Artery is not built again. A library without the rule (built before this change) is built again: the scripts look for a symbol of the rule in it.

## The sensors files

`config/sensors-vru.xml` holds the three sensors for the VRU runs: a camera (120 degrees, 80 m), a radar
(120 degrees, 150 m) and a lidar (360 degrees, 100 m), all front-mounted cones of Artery with a line-of-sight check;
their ranges and angles are set in `vru/omnetpp.ini`. See `docs/vru.md`.

`config/sensors-aoc.xml` keeps the four radars of the Artery example. It leaves out two sensors:

- the CAM sensor, which puts every vehicle known from its CAMs into the local model, and so into the CPMs;
- the see-through sensor, which has no line-of-sight check and detects objects behind obstacles.

See `docs/artery_notes.md` for the numbers.
