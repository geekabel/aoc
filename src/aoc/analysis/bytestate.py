"""Where the CPM bytes go (task P1): the bytes of a run split by the state of the objects reported, stopped or moving,
for every run of the control grid, and the split of the saving of a rule against the rules of ETSI.

    aoc-bytes-by-state ROOT [--out results/p1/bytes_by_state] [--warmup 60] [--reference etsi] [--jobs 1]

A CPM carries a header (the management and station data containers, the sensor information when due) and one
perceived object container per object. The logs give the size of each CPM and the objects inside it, not the size
of each container, so the bytes per object are read from the CPMs themselves: a least-squares line of the CPM size
against the number of objects over the non-empty CPMs of the run (``bytes_per_object`` is the slope,
``header_bytes`` the intercept). Each object inclusion is then worth the slope, attributed to the state of the
object at the time it was sent (stopped: speed under 0.5 m/s, the state of the rule), and the rest of the CPM is the
header. Everything is per sender-second, with the presence of the senders from ``truth`` as in ``aoc-control``.

Tables written to ``--out``:

  runs_state.csv   one row per run: the cell, the senders' seconds present, the CPMs and the inclusions per
                   sender-second by state, the fitted bytes per object and header bytes, the fit residual, the
                   bytes per sender-second attributed to the header, the stopped objects and the moving objects
  cells_state.csv  the same averaged over the seeds of each cell (condition x rule)
  pairs_state.csv  per condition: the bytes saved by each AoC rule against the reference, split by header, stopped
                   and moving, with the share of the saving that comes from the stopped objects
  summary.txt      the numbers of the paper in a few lines
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from aoc.analysis import control, grid, rulecheck

STOPPED_SPEED = 0.5                                  # m/s, the state of the rule (AocCpService.ned stoppedSpeed)
PARTS = ("header", "stopped", "moving")
AOC_RULES = ("aoc", "aoc2", "aocdev")


def fit_bytes_per_object(tx: pd.DataFrame) -> tuple[float, float, float]:
    """The least-squares line of the CPM size against the number of objects over the CPMs with at least one object:
    (bytes per object, header bytes, residual share of the bytes). With one distinct count only, the slope is undefined
    and the header is the smallest CPM."""
    t = tx[tx["n_objects"] > 0]
    if t.empty:
        return np.nan, np.nan, np.nan
    n = t["n_objects"].to_numpy(dtype=float)
    size = t["size_bytes"].to_numpy(dtype=float)
    if np.unique(n).size < 2:
        header = float(size.min())
        return np.nan, header, np.nan
    slope, intercept = np.polyfit(n, size, 1)
    residual = float(np.abs(size - (intercept + slope * n)).sum() / size.sum())
    return float(slope), float(intercept), residual


def run_split(folder: str, warmup: float = 60.0) -> dict:
    """The bytes of one exported run split by header, stopped objects and moving objects, per sender-second."""
    tables = rulecheck.read_run(folder)
    tx, obj, truth = tables["cpm_tx"], tables["cpm_obj"], tables["truth"]
    t_end = float(tables["info"].get("t_last_s", tx["t_tx"].max()))
    presence = rulecheck.presence_table(truth, warmup)
    senders = rulecheck.senders_table(tx, warmup, t_end, presence)
    present = float(senders["present_s"].sum()) if "present_s" in senders else np.nan
    if not np.isfinite(present) or present <= 0:
        present = float(len(senders)) * max(t_end - warmup, 1e-9)
    t = tx[tx["t_tx"] >= warmup]
    empty = (t["n_objects"] == 0) & ((t["has_sensor_info"] == 0) if "has_sensor_info" in t.columns else True)
    t = t[~empty]
    bytes_total = float(t["size_bytes"].sum())
    slope, header, residual = fit_bytes_per_object(t)
    o = obj[(obj["t_tx"] >= warmup) & obj["gt_match_id"].notna()].copy()
    o["speed"] = o["speed_cms"].fillna(0).astype(float) / 100.0
    o["state"] = np.where(o["speed"] < STOPPED_SPEED, "stopped", "moving")
    counts = o.groupby("state").size().reindex(["stopped", "moving"], fill_value=0)
    by_class = o.groupby(["class", "state"]).size()
    out = dict(seconds=round(t_end - warmup, 1), senders=int(len(senders)), present_s=round(present, 1),
               cpms_per_sender_s=round(len(t) / present, 4), objects_per_cpm=round(float(t["n_objects"].mean()), 3) if len(t) else np.nan,
               inclusions_stopped_per_sender_s=round(counts["stopped"] / present, 4), inclusions_moving_per_sender_s=round(counts["moving"] / present, 4),
               bytes_per_object=round(slope, 2) if np.isfinite(slope) else np.nan, header_bytes=round(header, 2) if np.isfinite(header) else np.nan,
               fit_residual=round(residual, 4) if np.isfinite(residual) else np.nan, bytes_per_sender_s=round(bytes_total / present, 2))
    if np.isfinite(slope):
        stopped_b, moving_b = slope * counts["stopped"], slope * counts["moving"]
        header_b = bytes_total - stopped_b - moving_b                  # the header takes the rest, residual included
        out.update(bytes_header=round(header_b / present, 2), bytes_stopped=round(stopped_b / present, 2), bytes_moving=round(moving_b / present, 2))
    else:
        out.update(bytes_header=np.nan, bytes_stopped=np.nan, bytes_moving=np.nan)
    for (cls, state), n in by_class.items():
        out["inclusions_%s_%s_per_sender_s" % (cls, state)] = round(n / present, 4)
    return out


def _job(args):
    folder, run, warmup, design_name = args
    design = grid.DESIGNS[design_name]
    cell = design.cell_of_run(run)
    try:
        out = run_split(folder, warmup)
        return dict(run=run, **{k: cell[k] for k in design.names}, seed=cell["seed"], **out)
    except Exception as exc:                                             # one bad run does not stop the grid
        return dict(run=run, **{k: cell[k] for k in design.names}, seed=cell["seed"], error="%s: %s" % (type(exc).__name__, exc))


def collect(root: str, warmup: float = 60.0, jobs: int = 1, design: grid.Design = grid.CONTROL, log=print) -> pd.DataFrame:
    found = control.find_runs(root, design)
    if found.empty:
        raise SystemExit("no exported run of the design %s under %s" % (design.config, root))
    args = [(row.folder, int(row.run), warmup, design.config) for row in found.itertuples()]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(_job, args))
    else:
        rows = [_job(a) for a in args]
    runs = pd.DataFrame(rows)
    if "error" in runs.columns:
        bad = runs[runs["error"].notna()]
        for row in bad.itertuples():
            log("run %d could not be read: %s" % (row.run, row.error))
        runs = runs[runs["error"].isna()].drop(columns=["error"])
    return runs.sort_values("run").reset_index(drop=True)


def cells(runs: pd.DataFrame, design: grid.Design = grid.CONTROL) -> pd.DataFrame:
    keys = [k for k in design.names]
    num = [c for c in runs.columns if c not in keys + ["run", "seed"] and pd.api.types.is_numeric_dtype(runs[c])]
    out = runs.groupby(keys, sort=True)[num].mean().round(3)
    out["seeds"] = runs.groupby(keys).size()
    return out.reset_index()


def pairs(runs: pd.DataFrame, reference: str = "etsi", rules=AOC_RULES, design: grid.Design = grid.CONTROL) -> pd.DataFrame:
    """Per condition and rule: the bytes per sender-second saved against the reference, split by part, mean over the
    common seeds; the share of the saving in the stopped objects."""
    cond = [k for k in design.names if k != "rule"]
    cols = ["bytes_per_sender_s", "bytes_header", "bytes_stopped", "bytes_moving", "inclusions_stopped_per_sender_s", "inclusions_moving_per_sender_s"]
    ref = runs[runs["rule"] == reference].set_index(cond + ["seed"])[cols]
    rows = []
    for rule in rules:
        r = runs[runs["rule"] == rule].set_index(cond + ["seed"])[cols]
        both = r.merge(ref, left_index=True, right_index=True, how="inner", suffixes=("_rule", "_ref"))
        if both.empty:
            continue
        for key, part in both.groupby(level=cond):
            m = part.mean()
            saved = m["bytes_per_sender_s_ref"] - m["bytes_per_sender_s_rule"]
            saved_parts = {p: m["bytes_%s_ref" % p] - m["bytes_%s_rule" % p] for p in PARTS}
            row = dict(zip(cond, key if isinstance(key, tuple) else (key,)))
            row.update(rule=rule, reference=reference, seeds=int(len(part)),
                       bytes_ref=round(m["bytes_per_sender_s_ref"], 1), bytes_rule=round(m["bytes_per_sender_s_rule"], 1),
                       ratio=round(m["bytes_per_sender_s_rule"] / m["bytes_per_sender_s_ref"], 3), saved=round(saved, 1),
                       **{"saved_%s" % p: round(v, 1) for p, v in saved_parts.items()},
                       share_stopped=round(saved_parts["stopped"] / saved, 3) if saved > 0 else np.nan,
                       share_moving=round(saved_parts["moving"] / saved, 3) if saved > 0 else np.nan,
                       share_header=round(saved_parts["header"] / saved, 3) if saved > 0 else np.nan,
                       stopped_ratio=round(m["inclusions_stopped_per_sender_s_rule"] / m["inclusions_stopped_per_sender_s_ref"], 3)
                       if m["inclusions_stopped_per_sender_s_ref"] > 0 else np.nan,
                       moving_ratio=round(m["inclusions_moving_per_sender_s_rule"] / m["inclusions_moving_per_sender_s_ref"], 3)
                       if m["inclusions_moving_per_sender_s_ref"] > 0 else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def format_summary(cells_table: pd.DataFrame, pairs_table: pd.DataFrame, reference: str) -> str:
    lines = ["Where the CPM bytes go (per sender-second, mean over the seeds; bytes per object fitted on the CPMs of each run)", ""]
    c = cells_table
    for rule in [reference] + [r for r in AOC_RULES if r in set(c["rule"])]:
        part = c[c["rule"] == rule]
        if part.empty:
            continue
        lines.append("%-8s bytes %6.0f = header %5.0f + stopped %5.0f + moving %5.0f   (bytes per object %5.1f, header %5.1f, fit residual %.3f)" % (
            rule, part["bytes_per_sender_s"].mean(), part["bytes_header"].mean(), part["bytes_stopped"].mean(), part["bytes_moving"].mean(),
            part["bytes_per_object"].mean(), part["header_bytes"].mean(), part["fit_residual"].mean()))
    lines.append("")
    p = pairs_table
    for rule in [r for r in AOC_RULES if r in set(p["rule"])]:
        part = p[p["rule"] == rule]
        for load, sub in part.groupby("load"):
            lines.append("%s against %s at load %s: saves %.0f to %.0f bytes per sender-second (ratio %.2f to %.2f); "
                         "of the saving, stopped objects %.0f to %.0f %%, moving objects %.0f to %.0f %%, header %.0f to %.0f %%; "
                         "inclusions of stopped objects at %.2f to %.2f of %s, moving at %.2f to %.2f" % (
                             rule, reference, load, sub["saved"].min(), sub["saved"].max(), sub["ratio"].min(), sub["ratio"].max(),
                             100 * sub["share_stopped"].min(), 100 * sub["share_stopped"].max(), 100 * sub["share_moving"].min(), 100 * sub["share_moving"].max(),
                             100 * sub["share_header"].min(), 100 * sub["share_header"].max(), sub["stopped_ratio"].min(), sub["stopped_ratio"].max(), reference,
                             sub["moving_ratio"].min(), sub["moving_ratio"].max()))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="The CPM bytes of the control grid split by the state of the objects reported")
    ap.add_argument("root", help="the folder of the exported control runs (aoc-control-N)")
    ap.add_argument("--out", default=os.path.join("results", "p1", "bytes_by_state"))
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--reference", default="etsi")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    if not os.path.isdir(args.root):
        ap.error("not a folder: %s" % args.root)
    os.makedirs(args.out, exist_ok=True)
    runs = collect(args.root, args.warmup, args.jobs)
    runs.to_csv(os.path.join(args.out, "runs_state.csv"), index=False)
    cells_table = cells(runs)
    cells_table.to_csv(os.path.join(args.out, "cells_state.csv"), index=False)
    pairs_table = pairs(runs, args.reference)
    pairs_table.to_csv(os.path.join(args.out, "pairs_state.csv"), index=False)
    text = format_summary(cells_table, pairs_table, args.reference)
    open(os.path.join(args.out, "summary.txt"), "w").write(text)
    sys.stdout.write(text)
    print("written: %s (runs_state.csv, cells_state.csv, pairs_state.csv, summary.txt); %d runs" % (args.out, len(runs)))


if __name__ == "__main__":
    main()
