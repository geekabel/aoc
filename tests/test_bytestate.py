"""Tests of the split of the CPM bytes by object state (aoc.analysis.bytestate, task P1): the fit of the bytes per
object, the split on a handmade run, the pairs against the reference, the command."""

import pathlib
import subprocess
import sys

import pandas as pd

from aoc.analysis import bytestate, grid
from tests.test_rulecheck import write_run

ROOT = pathlib.Path(__file__).resolve().parents[1]
SLOW = dict(c1=1.0, c2_stopped=4.5, c2_moving=1.0, p=1.1)  # the AoC periods: the stopped car every 4.5 s
FAST = dict(c1=0.3, c2_stopped=1.0, c2_moving=0.3, p=0.5)  # the ETSI periods: the stopped car every second


def test_the_fit_reads_the_bytes_per_object_of_the_handmade_cpms(tmp_path):
    write_run(tmp_path / "r", FAST)
    tx = pd.read_parquet(tmp_path / "r" / "parquet" / "cpm_tx.parquet")
    slope, header, residual = bytestate.fit_bytes_per_object(tx)
    assert (
        abs(slope - 30.0) < 1e-6 and abs(header - 40.0) < 1e-6 and residual < 1e-9
    )  # the writer puts 40 + 30 per object


def test_the_split_of_one_run_adds_up_and_the_stopped_car_costs_less_under_the_slow_periods(tmp_path):
    slow = bytestate.run_split(str(write_run(tmp_path / "slow", SLOW)), warmup=1.0)
    fast = bytestate.run_split(str(write_run(tmp_path / "fast", FAST)), warmup=1.0)
    for r in (slow, fast):
        assert abs(r["bytes_header"] + r["bytes_stopped"] + r["bytes_moving"] - r["bytes_per_sender_s"]) < 0.05
        assert r["bytes_per_object"] == 30.0 and r["header_bytes"] == 40.0
    assert slow["bytes_stopped"] < fast["bytes_stopped"] / 3  # every 4.5 s against every second
    assert slow["inclusions_passenger_car_stopped_per_sender_s"] < fast["inclusions_passenger_car_stopped_per_sender_s"]
    assert slow["bytes_per_sender_s"] < fast["bytes_per_sender_s"]


def _grid(root: pathlib.Path):
    """Two conditions (low/25 at load 0 and 12), two seeds, the rules etsi (fast) and aoc (slow)."""
    for load in (0, 12):
        for seed in (0, 1):
            for rule, periods in (("etsi", FAST), ("aoc", SLOW)):
                n = grid.CONTROL.run_number(seed, density="low", pen=25, rule=rule, load=load)
                write_run(root / ("aoc-control-%d" % n), periods)


def test_the_pairs_split_the_saving_and_most_of_it_is_the_stopped_car(tmp_path):
    _grid(tmp_path)
    runs = bytestate.collect(str(tmp_path), warmup=1.0)
    assert len(runs) == 8 and set(runs["rule"]) == {"etsi", "aoc"}
    cells = bytestate.cells(runs)
    assert len(cells) == 4 and (cells["seeds"] == 2).all()
    p = bytestate.pairs(runs, "etsi")
    assert len(p) == 2 and (p["rule"] == "aoc").all() and (p["seeds"] == 2).all()
    for row in p.itertuples():
        assert abs(row.saved_header + row.saved_stopped + row.saved_moving - row.saved) < 0.2
        assert (
            row.ratio < 0.8
            and row.share_stopped > 0
            and 0.99 < row.share_stopped + row.share_moving + row.share_header < 1.01
        )
        assert row.stopped_ratio < row.moving_ratio  # the stopped car is thinned the most
    text = bytestate.format_summary(cells, p, "etsi")
    assert "aoc against etsi at load 0" in text and "stopped objects" in text


def test_the_command(tmp_path):
    _grid(tmp_path / "runs")
    out = tmp_path / "out"
    r = subprocess.run(
        [sys.executable, "-m", "aoc.analysis.bytestate", str(tmp_path / "runs"), "--out", str(out), "--warmup", "1"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr
    for name in ("runs_state.csv", "cells_state.csv", "pairs_state.csv", "summary.txt"):
        assert (out / name).is_file()
    assert "8 runs" in r.stdout
