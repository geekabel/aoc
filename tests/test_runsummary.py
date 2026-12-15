"""The summaries printed by the workstation scripts: one run, and the load levels of the control grid."""

import json

import pandas as pd

from aoc.analysis import runsummary


def write_run(folder, n, load, cbr, t_last=60.0):
    d = folder / ("aoc-control_load-%d" % n) / "parquet"
    d.mkdir(parents=True)
    info = {
        "result": "PASS",
        "t_last_s": t_last,
        "steps": 600,
        "variables": {"load": str(load)},
        "receivers": ["ego"],
        "rows": {"observations": 10, "local": 5, "cpm_tx": 40, "cpm_rx": 30},
        "objects_true": 3,
        "size_bytes": {"observations": 1000, "cpm_tx": 2000},
        "checks": {
            "local_rows_of_receivers": 5,
            "local_rows_all": 10,
            "cpm_rx_matched_to_a_sent_cpm": 30,
            "cpm_rx_rows": 30,
        },
    }
    (d / "export_summary.json").write_text(json.dumps(info))
    pd.DataFrame({"t_rx": [5.0, 20.0, 30.0, 40.0], "cbr": [0.9, cbr, cbr, cbr]}).to_parquet(d / "cpm_rx.parquet")
    pd.DataFrame({"t_tx": [5.0, 20.0, 25.0, 30.0, 35.0, 40.0], "tx_id": [1, 1, 2, 1, 2, 1]}).to_parquet(
        d / "cpm_tx.parquet"
    )
    (folder / ("run-%d.log" % n)).write_text("... Elapsed: 12.5s\n")
    return d


def test_quick_run_lines(tmp_path):
    d = write_run(tmp_path, 0, 0, 0.1)
    text = runsummary.quick_run(str(d / "export_summary.json"))
    assert "quick run: exporter PASS, 60.0 s simulated, 600 steps" in text
    assert "rows: observations 10, local 5, cpm_tx 40, cpm_rx 30; objects 3; parquet 0.0 MB" in text
    assert "local rows kept: 5 of 10" in text and "30 of 30" in text


def test_load_levels_table(tmp_path):
    ini = tmp_path / "omnetpp.ini"
    ini.write_text("[General]\n*.rsu*.middleware.LOAD.rate = 25 Hz\n")
    write_run(tmp_path, 0, 0, 0.1)
    write_run(tmp_path, 1, 12, 0.5)
    text = runsummary.load_levels(str(tmp_path), "control_load", str(ini))
    lines = text.split("\n")
    assert lines[1].split() == ["run", "load", "cars", "cbr_mean", "cbr_p95", "cpm_hz", "load_pkt/s", "wall"]
    first, second = lines[2].split(), lines[3].split()
    # after the warm-up of 10 s: 3 CPM rows with cbr 0.1, 5 CPMs of 2 senders over 50 s
    assert first[:3] == ["0", "0", "2"] and first[3] == "0.1000" and first[5] == "0.05" and first[6] == "0"
    assert second[:2] == ["1", "12"] and second[6] == "300" and second[7:] == ["12.5", "s"]


def test_main_needs_the_ini_with_load_levels(tmp_path, capsys):
    write_run(tmp_path, 0, 0, 0.1)
    assert runsummary.main([str(tmp_path / "aoc-control_load-0")]) == 0
    assert "quick run: exporter PASS" in capsys.readouterr().out
    assert runsummary.main([str(tmp_path), "--load-levels", "control_load"]) == 2
    assert runsummary.main([str(tmp_path / "missing")]) == 1
