"""The receiver-side ablations of E4 (aoc.analysis.ablation): the
variants, the replay per variant, the paired tables.
"""

import pathlib
import pickle
import subprocess
import sys
from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd
import pytest
from test_gridreplay import grid_scenario, write_grid_run

from aoc.analysis import ablation, grid, gridreplay
from aoc.fusion.alignment import Q_BY_CLASS, Q_DEFAULT
from aoc.fusion.discounting import TrustModel
from aoc.io.synthetic import write_run

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_variants_change_one_setting_of_the_trust_model():
    q = {k: v * 1.5 for k, v in Q_BY_CLASS.items()}
    base, weather = ablation.trust_of("base", q)
    assert base == TrustModel(q_by_class=q) and weather is None and base.epsilon == 1.5
    settings, _ = ablation.settings_of("qhalf", q)
    assert (
        set(settings) == {"q_by_class", "q_default"}
        and TrustModel(**settings).sensor_tables is TrustModel().sensor_tables
    )  # the default tables stay
    pickle.dumps(settings)  # the settings go through a process pool; the model would not
    eps1, _ = ablation.trust_of("eps1", q)
    assert eps1.epsilon == 1.0 and eps1.q_by_class == q
    eps2, _ = ablation.trust_of("eps2", q)
    assert eps2.epsilon == 2.0
    half, _ = ablation.trust_of("qhalf", q)
    assert (
        half.q_by_class == {k: v * 0.5 for k, v in q.items()}
        and half.q_default == pytest.approx(Q_DEFAULT * 0.5)
        and half.epsilon == 1.5
    )
    double, _ = ablation.trust_of("qdouble", None)
    assert double.q_by_class == {k: v * 2 for k, v in Q_BY_CLASS.items()}
    rain, weather = ablation.trust_of("rain", q)
    assert rain == base and weather == "rain"
    with pytest.raises(ValueError, match="unknown variant"):
        ablation.trust_of("fog")


def test_the_default_runs_are_the_etsi_runs_of_the_first_two_seeds():
    runs = ablation.default_runs()
    assert len(runs) == 24 and runs == sorted(runs)
    cells = [grid.GRID.cell_of_run(n) for n in runs]
    assert all(c["msg"] == "etsi" and c["seed"] in (0, 1) and c["kind"] == "evaluation" for c in cells)
    assert len({(c["density"], c["pen"]) for c in cells}) == 12


def test_paired_and_aggregate_on_a_fake_table(tmp_path):
    base = pd.DataFrame(
        [
            dict(
                run=n,
                way=w,
                hold=5.0,
                calibration_error=0.02 + 0.01 * (w == "B4"),
                brier=0.1,
                awareness_ratio=0.8,
                stale_rate=0.2,
                ghost_rate=0.01,
                coverage=0.4,
                sharpness=0.4,
                rmse=0.5,
                msg="etsi",
                density="low",
                pen=10,
                seed=n % 4,
                kind="evaluation",
            )
            for n in (0, 1, 48, 49)
            for w in ablation.WAYS
        ]
    )
    other = base[base["way"] == "B3"].copy()
    other["calibration_error"] = (
        other["calibration_error"] + 0.005 + 0.001 * other["run"]
    )  # a little worse, more on the later runs
    row = ablation.paired(base, other, "B3", 5.0)
    assert (
        row["runs"] == 4
        and row["calibration_error_base"] == pytest.approx(0.02)
        and row["calibration_error_diff"] == pytest.approx(0.0295)
    )
    assert row["calibration_error_variant"] == pytest.approx(0.0495)
    assert row["calibration_error_diff_lo"] < row["calibration_error_diff"] < row["calibration_error_diff_hi"]
    assert row["brier_diff"] == 0 and row["brier_diff_max_abs"] == 0
    assert ablation.paired(base, other.iloc[0:0], "B3", 5.0)["runs"] == 0
    # the cautious rule off on the base: B4 against B3
    base.to_csv(tmp_path / "metrics.csv", index=False)
    tables = ablation.aggregate(str(tmp_path / "nothing"), str(tmp_path / "metrics.csv"), runs=(0, 1, 48, 49, 7))
    t = tables["ablations"]
    assert (
        list(t["variant"]) == ["cautious_off"]
        and t.iloc[0]["calibration_error_diff"] == pytest.approx(0.01)
        and t.iloc[0]["runs"] == 4
    )
    assert len(tables["metrics"]) == len(base) and set(tables["metrics"]["variant"]) == {
        "d3"
    }  # the base rows of the runs asked for
    assert (
        ablation.aggregate(str(tmp_path / "nothing"), str(tmp_path / "metrics.csv"))["ablations"].iloc[0]["runs"] == 2
    )  # the default runs: 0 and 1
    assert "cautious_off" in ablation.format_summary(t)
    assert ablation.format_summary(pd.DataFrame()) == "no variant replayed yet"


def test_the_replay_of_the_variants_and_the_tables(tmp_path):
    """Two synthetic runs of the grid: the base variant gives the rows of a replay of D3 again, eps2 and qhalf move the
    metrics, and the tables line the variants up with the base rows.
    """
    root = tmp_path / "grid"
    for n, seed in ((0, 0), (1, 1)):
        write_grid_run(root / ("aoc-grid-%d" % n) / "parquet", n, seed=seed)
    d3 = tmp_path / "d3"
    d3.mkdir()
    q = ["pedestrian=0.1"]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "aoc.analysis.gridreplay",
            str(root),
            "--out",
            str(d3),
            "--jobs",
            "1",
            "--warmup",
            "2",
            "--q",
        ]
        + q,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    qfit = tmp_path / "qfit.csv"
    pd.DataFrame([dict(cls="pedestrian", q_fitted=0.1, fitted=True)]).to_csv(qfit, index=False)
    out = tmp_path / "e4"
    cmd = [
        sys.executable,
        "-m",
        "aoc.analysis.ablation",
        str(root),
        "--out",
        str(out),
        "--variants",
        "base,eps2,qhalf",
        "--runs",
        "0,1",
        "--q-from",
        str(qfit),
        "--warmup",
        "2",
        "--jobs",
        "2",
        "--base",
        str(d3 / "metrics.csv"),
    ]  # two jobs: the pool must take the work
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        "q of D3: pedestrian 0.1" in proc.stdout
        and "eps2: 2 run(s) found, 0 done before, 2 to replay (epsilon 2" in proc.stdout
    )
    assert "largest difference 0 (the same)" in proc.stdout
    for v in ("base", "eps2", "qhalf"):
        assert (out / v / "run-000-hold-5.json").is_file() and (out / v / "run-001-hold-5.json").is_file()
    table = pd.read_csv(out / "ablations.csv")
    assert (
        set(table["variant"]) == {"base", "eps2", "qhalf", "cautious_off"}
        and (table[table["variant"] != "cautious_off"]["runs"] == 2).all()
    )
    b3 = table[(table["way"] == "B3")].set_index("variant")
    assert b3.loc["base", "calibration_error_diff_max_abs"] == 0 and b3.loc["base", "brier_diff_max_abs"] == 0
    assert (
        b3.loc["eps2", "calibration_error_variant"] != b3.loc["eps2", "calibration_error_base"]
    )  # a wider tolerance changes the belief
    assert b3.loc["qhalf", "brier_variant"] != b3.loc["qhalf", "brier_base"]
    assert table[table["variant"] == "cautious_off"].iloc[0]["runs"] == 2  # the runs asked for, not every D3 run
    assert np.isfinite(b3.loc["eps2", "calibration_error_diff_lo"])  # two runs give an interval
    metrics = pd.read_csv(out / "metrics.csv")
    assert set(metrics["variant"]) == {"d3", "base", "eps2", "qhalf"} and len(metrics) == 4 * 2 * 5
    # the second call replays nothing and only aggregates
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0 and "2 done before, 0 to replay" in proc.stdout
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "aoc.analysis.ablation",
            "--aggregate",
            "--out",
            str(out),
            "--base",
            str(d3 / "metrics.csv"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and "written" in proc.stdout
    proc = subprocess.run(cmd[:-2] + ["--variants", "fog"], capture_output=True, text=True)
    assert proc.returncode == 2 and "unknown variant" in proc.stdout
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "aoc.analysis.ablation",
            str(tmp_path / "nowhere"),
            "--out",
            str(out / "x"),
            "--q-from",
            str(qfit),
            "--base",
            str(d3 / "metrics.csv"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and "no exported run" in proc.stdout


def test_replay_run_takes_a_trust_model_and_a_weather(tmp_path):
    folder = write_grid_run(tmp_path / "aoc-grid-13" / "parquet", 13)
    base = gridreplay.replay_run(str(folder), holds=(5.0,), warm_up=2.0, events=False)
    wide = gridreplay.replay_run(str(folder), holds=(5.0,), warm_up=2.0, events=False, trust=TrustModel(epsilon=2.0))
    assert base["epsilon"] == 1.5 and wide["epsilon"] == 2.0 and base["weather"] is None
    b = pd.DataFrame(base["metrics"]).set_index("way")
    w = pd.DataFrame(wide["metrics"]).set_index("way")
    assert (
        b.loc["B3", "calibration_error"] != w.loc["B3", "calibration_error"]
        and b.loc["B1", "calibration_error"] == w.loc["B1", "calibration_error"]
    )
    rain = gridreplay.replay_run(str(folder), holds=(5.0,), warm_up=2.0, events=False, weather="rain")
    assert rain["weather"] == "rain"
    # with a sensor the tables know, the rain thins the rows the sensors give and the metrics move

    folder2 = tmp_path / "aoc-grid-14" / "parquet"
    folder2.mkdir(parents=True)
    write_run(dc_replace(grid_scenario(0), sensor_name="Radar"), folder2)
    clear = gridreplay.replay_run(str(folder2), holds=(5.0,), warm_up=2.0, events=False, receivers="egos")
    wet = gridreplay.replay_run(str(folder2), holds=(5.0,), warm_up=2.0, events=False, receivers="egos", weather="rain")
    c = pd.DataFrame(clear["metrics"]).set_index("way")
    w = pd.DataFrame(wet["metrics"]).set_index("way")
    assert (
        (c["received_rows"] != w["received_rows"]).any()
        or (c["ticks"] != w["ticks"]).any()
        or (c["brier"] != w["brier"]).any()
    )
