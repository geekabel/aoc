"""Short summaries printed by the workstation scripts: one quick run, or the load levels of the control grid."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import pandas as pd


def quick_run(summary_file: str) -> str:
    """The lines that sum up one exported run from its export_summary.json."""
    with open(summary_file) as f:
        info = json.load(f)
    rows = info.get("rows", {})
    checks = info.get("checks") or {}
    size_mb = sum(info.get("size_bytes", {}).values()) / 1e6
    return "\n".join(
        [
            "quick run: exporter %s, %s s simulated, %d steps, variables %s"
            % (info.get("result"), info.get("t_last_s"), info.get("steps") or 0, info.get("variables")),
            "receivers exported: %s" % ", ".join(info.get("receivers") or ["all"]),
            "rows: observations %s, local %s, cpm_tx %s, cpm_rx %s; objects %s; parquet %.1f MB"
            % (
                rows.get("observations"),
                rows.get("local"),
                rows.get("cpm_tx"),
                rows.get("cpm_rx"),
                info.get("objects_true"),
                size_mb,
            ),
            "local rows kept: %s of %s (the receivers' share); CPM rows matched to a sent CPM: %s of %s"
            % (
                checks.get("local_rows_of_receivers"),
                checks.get("local_rows_all"),
                checks.get("cpm_rx_matched_to_a_sent_cpm"),
                checks.get("cpm_rx_rows"),
            ),
        ]
    )


def load_station_rate(ini_file: str) -> float:
    """The packets per second of one load station, read from the OMNeT++ configuration."""
    with open(ini_file) as f:
        m = re.search(r"^\*\.rsu\*\.middleware\.LOAD\.rate\s*=\s*([0-9.]+)\s*Hz", f.read(), re.M)
    return float(m.group(1)) if m else float("nan")


def wall_time(log_file: str) -> str:
    """The elapsed time printed at the end of an OMNeT++ log, or an empty string."""
    try:
        with open(log_file) as f:
            found = re.findall(r"Elapsed: ([0-9.]+)s", f.read())
    except OSError:
        return ""
    return found[-1] + " s" if found else ""


def load_levels(results: str, config: str, ini_file: str, warmup: float = 10.0) -> str:
    """One line per run of the load-level configuration: the busy ratio seen by the receivers and the CPM rate."""
    rate = load_station_rate(ini_file)
    lines = [
        "load level: the busy ratio and the time of a run of 60 s (high density, 100 %, the rules of ETSI); "
        "load = the load stations",
        "%-6s %-6s %-9s %-9s %-9s %-9s %-11s %s"
        % ("run", "load", "cars", "cbr_mean", "cbr_p95", "cpm_hz", "load_pkt/s", "wall"),
    ]
    folders = glob.glob(os.path.join(results, "aoc-%s-*" % config))
    for folder in sorted(folders, key=lambda f: int(f.rsplit("-", 1)[1])):
        n = int(folder.rsplit("-", 1)[1])
        with open(os.path.join(folder, "parquet", "export_summary.json")) as f:
            info = json.load(f)
        rx = pd.read_parquet(os.path.join(folder, "parquet", "cpm_rx.parquet"))
        tx = pd.read_parquet(os.path.join(folder, "parquet", "cpm_tx.parquet"))
        rx, tx = rx[rx["t_rx"] >= warmup], tx[tx["t_tx"] >= warmup]
        seconds = float(info.get("t_last_s") or 60) - warmup
        senders = tx["tx_id"].nunique()
        load = int(info.get("variables", {}).get("load", 0))
        lines.append(
            "%-6d %-6d %-9d %-9.4f %-9.4f %-9.2f %-11.0f %s"
            % (
                n,
                load,
                senders,
                rx["cbr"].mean(),
                rx["cbr"].quantile(0.95),
                len(tx) / seconds / max(senders, 1),
                load * rate,
                wall_time(os.path.join(results, "run-%d.log" % n)),
            )
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sum up one exported run, or the load levels of the control grid.")
    ap.add_argument("path", help="the run folder (aoc-<config>-<n>), or the results folder with --load-levels")
    ap.add_argument("--load-levels", metavar="CONFIG", default=None, help="the load-level table of this configuration")
    ap.add_argument("--ini", default=None, help="the omnetpp.ini of the grid (with --load-levels)")
    args = ap.parse_args(argv)
    try:
        if args.load_levels:
            if not args.ini:
                print("ERROR: --load-levels needs --ini")
                return 2
            print(load_levels(args.path, args.load_levels, args.ini))
        else:
            print(quick_run(os.path.join(args.path, "parquet", "export_summary.json")))
    except (OSError, ValueError, KeyError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
