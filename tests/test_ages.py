"""Tests of the age check against the law of the note (task C2), on synthetic single links."""
import numpy as np
import pandas as pd
import pytest

from aoc.analysis import ages
from aoc.analysis.ages import GRID, cdf_of_gaps, check_ages, compare_grid, compare_run, gaps_of_window, law_noise, mean_of_gaps, theory_cdf
from aoc.io.synthetic import Car, Scenario, write_run
from aoc.theory.averages import mean_age_periodic


def has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def link_scenario(period, loss, seed=0, duration=330.0):
    cars = (Car("object", x=300.0, vx=10.0), Car("sender", x=260.0, vx=10.0), Car("receiver", x=80.0, vx=10.0))
    return Scenario(cars, duration=duration, sensor_range=65.0, cpm_period=period, delay=0.02, loss=loss, seed=seed,
                    name="link-T%g-p%g" % (period, loss))


def test_gaps_cdf_and_mean_by_hand():
    assert gaps_of_window(np.array([5.0, 12.0, 13.5]), 20.0, t_start=10.0).tolist() == [1.5, 6.5]
    assert gaps_of_window(np.array([5.0]), 20.0, t_start=10.0).tolist() == [] and gaps_of_window(np.array([]), 20.0).tolist() == []
    gaps = np.array([1.0, 1.0, 2.0])
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    assert cdf_of_gaps(gaps, grid).tolist() == pytest.approx([0.0, 1.5 / 4, 3 / 4, 3.5 / 4, 1.0, 1.0])
    assert mean_of_gaps(gaps) == pytest.approx((1 + 1 + 4) / (2 * 4))
    assert np.isnan(cdf_of_gaps(np.array([]), grid)).all() and np.isnan(mean_of_gaps(np.array([])))


def test_law_and_its_noise():
    assert theory_cdf(np.array([0.0, 0.25, 0.5, 1.0]), 0.5, 0.0).tolist() == pytest.approx([0.0, 0.5, 1.0, 1.0])        # no loss: uniform on [0, T]
    assert theory_cdf(np.array([0.0, 1.0, 2.0]), 1.0, 0.5).tolist() == pytest.approx([0.0, 0.5, 0.75])                # p^k left after k periods
    sd, ks = law_noise(1.0, 0.0, 640.0, draws=50)
    assert sd == pytest.approx(0.0, abs=1e-9) and ks == pytest.approx(0.0, abs=1e-9)                                  # no loss: no noise
    sd, ks = law_noise(1.0, 0.3, 640.0, draws=200)
    assert 0.03 < sd / mean_age_periodic(1.0, 0.3) < 0.07 and 0.02 < ks < 0.08
    assert all(np.isnan(v) for v in law_noise(1.0, 0.3, 0.5))


def test_one_link_follows_the_law(tmp_path):
    write_run(link_scenario(0.5, 0.3), tmp_path / "aoc-link-0" / "parquet")
    row = compare_run(tmp_path / "aoc-link-0" / "parquet", draws=200)
    assert row["T"] == 0.5 and row["p"] == 0.3 and row["links"] == 2 and row["receptions"] > 800
    assert row["window_s"] == pytest.approx(2 * (330.0 - 10.0), abs=2.0)                                              # the two links pooled
    assert 2 * 0.7 * 320 / 0.5 * 0.9 < row["receptions"] < 2 * 0.7 * 320 / 0.5 * 1.1
    assert row["mean_law"] == pytest.approx(mean_age_periodic(0.5, 0.3), abs=1e-4)
    assert abs(row["rel_gap"]) < 3 * row["rel_noise"] + 0.01 and row["ks"] < 0.05
    assert row["d0_median"] == pytest.approx(0.02, abs=1e-4) and row["d0_p95"] == pytest.approx(0.02, abs=1e-4)
    assert len(row["cdf"]) == len(GRID) and row["cdf"][0] == 0.0 and row["cdf"][-1] == pytest.approx(1.0)
    assert check_ages(pd.DataFrame([row])) == []
    # the same run with settings that lie about the loss
    liar = dict(row, p=0.0, mean_law=round(mean_age_periodic(0.5, 0.0), 4), rel_noise=0.0, ks_noise=0.0)
    liar["rel_gap"] = round(liar["mean_measured"] / liar["mean_law"] - 1.0, 4)
    liar["ks"] = round(float(np.max(np.abs(row["cdf"] - theory_cdf(GRID, 0.5, 0.0)))), 4)
    problems = check_ages(pd.DataFrame([liar]))
    assert any("mean age" in p for p in problems) and any("distribution functions differ" in p for p in problems)
    # over several runs, a small systematic error that no single run shows is caught
    biased = pd.DataFrame([dict(row, rel_gap=0.04, rel_noise=0.005, ks=0.01, ks_noise=0.02) for _ in range(6)])
    assert any("systematic" in p for p in check_ages(biased)) and check_ages(biased.assign(rel_gap=[0.04, -0.04, 0.03, -0.03, 0.01, -0.01])) == []


def test_grid_and_command(tmp_path, capsys):
    k = 0
    for period in (0.5, 0.2):
        for loss in (0.0, 0.3):
            write_run(link_scenario(period, loss, seed=k, duration=200.0), tmp_path / ("aoc-link-%d" % k) / "parquet")
            k += 1
    table = compare_grid(tmp_path, draws=100)
    assert len(table) == 4 and list(table["p"]) == [0.0, 0.0, 0.3, 0.3] and list(table["T"]) == [0.5, 0.2, 0.5, 0.2]
    assert check_ages(table) == []
    assert (table.loc[table["p"] == 0.0, "rel_gap"].abs() < 0.01).all()                       # no loss: the age is uniform on [0, T]
    figure = tmp_path / "f3.png"
    assert ages.main([str(tmp_path), "--out", str(figure), "--table", str(tmp_path / "ages.csv"), "--draws", "100"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("C2 AGE CHECK") and "result:              PASS" in text
    if has_matplotlib():
        assert figure.stat().st_size > 1000 and "figure:" in text
    else:
        assert not figure.exists() and "figure:" not in text
    assert len(pd.read_csv(tmp_path / "ages.csv")) == 4
    assert ages.main([str(tmp_path / "nothing")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ages.main([str(empty)]) == 3


def test_the_curves_go_through_a_csv_and_back():
    grid = ages.GRID
    table = pd.DataFrame([dict(folder="a", run_id="r0", T=0.5, p=0.1, cdf=np.clip(grid / 2.0, 0, 1)),
                          dict(folder="b", run_id="r1", T=1.0, p=0.1, cdf=np.clip(grid / 4.0, 0, 1)),
                          dict(folder="c", run_id="r2", T=1.0, p=0.3, cdf=None)])
    long = ages.cdf_table(table)
    assert set(long["folder"]) == {"a", "b"} and len(long) == 2 * len(grid) and list(long.columns) == ["row", "folder", "T", "p", "age", "cdf"]
    back = ages.table_with_cdf(table.drop(columns=["cdf"]), long)
    assert np.allclose(back.loc[0, "cdf"], table.loc[0, "cdf"]) and np.allclose(back.loc[1, "cdf"], table.loc[1, "cdf"]) and back.loc[2, "cdf"] is None
