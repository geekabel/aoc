# Age of Confidence (AoC)

Python package and Artery extension of the Age of Confidence work: how the age of a shared object,
the message loss and the channel load change the trust a vehicle can put in this object, and which
message rate a target trust needs.

## Layout

| Folder | Content |
| --- | --- |
| `src/aoc/theory/` | The confidence curve, its averages under updates with loss, the needed message rates |
| `src/aoc/io/` | Export of the Artery logs to parquet, schema of the observations table, synthetic runs |
| `src/aoc/fusion/` | Replay of a run, noise and sensor models, alignment, association, evidence, discount by age, combination, kinematic fusion |
| `src/aoc/analysis/` | Metrics of a run, checks of the simulation runs, calibration of q, the grids and their analysis |
| `artery-ext/` | The logger, the CP service with the AoC generation rule, the scenarios and the workstation scripts (see its README) |
| `tests/` | The tests, with two short runs in `tests/data` |
| `docs/` | The schema of the observations table, written by `make schema` |

## Install

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make check          # ruff, then the tests
```

## Commands

Each command takes the folder of an exported run or of a results folder. `COMMAND --help` lists the options.

| Command | What it does |
| --- | --- |
| `aoc-export RUN` | Turns the logs of one run into parquet files |
| `aoc-synthetic OUT [--scenario NAME]` | Writes a small synthetic run whose right answer is known |
| `aoc-replay RUN [--weather rain]` | Replays an exported run: noise model, sensor tables, every vehicle |
| `aoc-associate RUN` | Checks the association of a run against the ground truth |
| `aoc-evidence RUN` | Builds and checks the existence and class evidence of every object |
| `aoc-discount RUN` | Lowers the existence evidence by the age; compares full trust, cutoff and the discount |
| `aoc-combine RUN` | Runs the evidential chain and fuses the evidence of each object |
| `aoc-kinematics RUN` | Fuses the positions and speeds of each object by covariance intersection |
| `aoc-evaluate RUN` | Runs the whole pipeline for the five ways and prints the metrics |
| `aoc-sensors [--write FILE]` | Prints the sensor models and the weather tables |
| `aoc-link RESULTS [--grid]` | Checks the single-link runs against their period and loss |
| `aoc-ages RESULTS [--out F.pdf]` | Compares the age at the receiver with the law and draws it |
| `aoc-ealpha RESULTS [--out F.pdf]` | Measures the average confidence on the single-link runs against the law |
| `aoc-vru RESULTS [--pilot]` | Prints the timeline of the occlusion event of each VRU run |
| `aoc-pilot RESULTS [--figure F.pdf]` | Runs the whole pipeline on the VRU runs |
| `aoc-grid RESULTS [--design control]` | Indexes the runs of a grid: what is done, what is missing |
| `aoc-gridcheck RESULTS` | Checks every run of the core grid against its cell |
| `aoc-fit-q RESULTS` | Fits the motion intensity q per class on the calibration runs |
| `aoc-replay-grid RESULTS --out DIR` | Replays the five ways on every run of the grid (hours) |
| `aoc-database [--results DIR]` | Builds the results database from the grid tables |
| `aoc-grid-figures [--results DIR]` | Draws the figures of the core grid from the database |
| `aoc-rulecheck RUN [--against OTHER]` | Checks the AoC generation rule in an exported run |
| `aoc-control ROOT [--jobs N]` | Analyses the control grid: metrics per run, paired rules, verdicts |
| `aoc-run-summary RUN` | Sums up one exported run (or the load levels of the control grid with `--load-levels`) |
| `aoc-bytes-by-state ROOT` | Splits the CPM bytes of the control runs by header, stopped and moving objects |
| `aoc-ablate ROOT --out DIR` | The receiver-side ablations on the core grid (hours) |

## Working on the code

See `CONTRIBUTING.md`: branches, commit messages and the style rules of the code.
