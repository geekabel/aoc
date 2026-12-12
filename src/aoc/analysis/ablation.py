"""The receiver-side ablations of the plan (task E4): the replay of the core grid with a changed setting, against the replay of D3.

The plan asks, for the receiver side (B3, the discount by age with the cautious rule): vary the tolerance epsilon of the
reliability curve (1 m, 1.5 m, 2 m), mis-specify the motion value q (half, double), switch the cautious rule off (B4
against B3), and a rain subset. Each one is a *variant* of the replay of D3 (``aoc-replay-grid``): the same runs, the
same receivers, the same noise and the same hold, with one setting changed on the receiver side:

    base      the settings of D3 (a check: the replay must give the rows of ``results/d3/metrics.csv`` again)
    eps1      the trust model takes epsilon = 1 m (the evaluation keeps its tolerance of 1.5 m: what the receiver
              believes is judged at the tolerance of the plan)
    eps2      epsilon = 2 m
    qhalf     every motion value q halved (the receiver thinks the objects move more regularly than they do)
    qdouble   every q doubled
    rain      the sensor tables of the rain (the detections the sensors miss and the reliability of the on-board
              sensors), for the receivers and the senders alike; the trust model follows the weather of the run

The cautious rule off is B4 of the base itself, so it needs no replay. The default runs are the message configuration
``etsi`` of every density and penetration, seeds 0 and 1 (24 runs): the message configuration is the axis these
settings do not touch, and a replay of a dense run takes half an hour.

    aoc-ablate ROOT --out results/e4/replay [--variants eps1,eps2,qhalf,qdouble,rain] [--runs 0,1,...] [--q-from results/d3/qfit.csv]
               [--jobs N] [--warmup 60] [--receivers all]
    aoc-ablate --aggregate --out results/e4/replay --base results/d3/metrics.csv [--hold 5]

The replay writes one JSON file per run under ``out/<variant>/`` (the files of ``aoc-replay-grid``; a run whose file
exists is not replayed again). ``--aggregate`` reads them with the base rows of D3 for the same runs and writes
``metrics.csv`` (one row per variant, run, way and hold), ``ablations.csv`` (one row per variant and way: the mean of
each metric in the base and in the variant, the paired difference over the runs with its interval) and
``summary.txt``. The row ``cautious_off`` compares B4 with B3 on the base; the row ``base`` (when replayed) reports the
largest difference with the rows of D3, which must be zero.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from aoc.analysis import grid, gridreplay
from aoc.analysis.database import mean_ci
from aoc.analysis.gridcheck import parse_numbers
from aoc.fusion.alignment import Q_BY_CLASS
from aoc.fusion.discounting import TrustModel, _q_options

VARIANTS = {
    "base": dict(),
    "eps1": dict(epsilon=1.0),
    "eps2": dict(epsilon=2.0),
    "qhalf": dict(q_scale=0.5),
    "qdouble": dict(q_scale=2.0),
    "rain": dict(weather="rain"),
}
DEFAULT_VARIANTS = ("eps1", "eps2", "qhalf", "qdouble", "rain")
METRICS = ["calibration_error", "brier", "awareness_ratio", "stale_rate", "ghost_rate", "coverage", "sharpness", "rmse"]
WAYS = ("B3", "B4", "B2", "B1", "B0")
KEY = ["run", "way", "hold"]


def default_runs(design: grid.Design = grid.GRID, msg: str = "etsi", seeds=(0, 1)) -> list[int]:
    """The runs of the ablations: one message configuration, every density and penetration, the given seeds."""
    out = []
    for density in design.factors["density"]:
        for pen in design.factors["pen"]:
            for seed in seeds:
                out.append(design.run_number(seed, density=density, pen=pen, msg=msg))
    return sorted(out)


def settings_of(variant: str, q_by_class: dict | None = None) -> tuple[dict, str | None]:
    """The settings of the trust model of a variant (the keyword arguments of TrustModel that differ from the defaults, starting from
    the trust model of D3: the fitted q) and its weather. Settings, not a model: they go through a process pool."""
    if variant not in VARIANTS:
        raise ValueError("unknown variant %r; the variants are %s" % (variant, ", ".join(VARIANTS)))
    setting = VARIANTS[variant]
    settings = dict(q_by_class=dict(q_by_class)) if q_by_class else {}
    if "epsilon" in setting:
        settings["epsilon"] = float(setting["epsilon"])
    if "q_scale" in setting:
        scale = float(setting["q_scale"])
        base = TrustModel(**settings)
        settings["q_by_class"] = {k: v * scale for k, v in base.q_by_class.items()}
        settings["q_default"] = base.q_default * scale
    return settings, setting.get("weather")


def trust_of(variant: str, q_by_class: dict | None = None) -> tuple[TrustModel, str | None]:
    """The trust model and the weather of a variant."""
    settings, weather = settings_of(variant, q_by_class)
    return TrustModel(**settings), weather


def replay(root: str, out: str, variants, runs, q_by_class: dict | None, jobs: int = 1, warmup: float = gridreplay.WARM_UP,
           receivers: str = "all", holds=gridreplay.DEFAULT_HOLDS, log=print) -> dict:
    """Replays the runs for each variant into out/<variant>/ (the files of aoc-replay-grid). Returns the counts per variant."""
    found = gridreplay.find_runs(root, set(runs) if runs is not None else None)
    if not found:
        raise FileNotFoundError("no exported run under %s%s" % (root, " among the runs asked for" if runs is not None else ""))
    report = {}
    for variant in variants:
        settings, weather = settings_of(variant, q_by_class)
        trust = TrustModel(**settings)
        folder = os.path.join(out, variant)
        os.makedirs(folder, exist_ok=True)
        todo = [(f, gridreplay.result_path(folder, n, holds), holds, q_by_class, receivers, warmup, False, dict(trust=settings, weather=weather))
                for n, f in found if not os.path.isfile(gridreplay.result_path(folder, n, holds))]
        log("%s: %d run(s) found, %d done before, %d to replay (epsilon %g, q x%g, weather %s)" % (
            variant, len(found), len(found) - len(todo), len(todo), trust.epsilon, float(VARIANTS[variant].get("q_scale", 1.0)), weather or "of the run"))
        results = []
        if todo and jobs > 1:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                for r in pool.map(gridreplay._work, todo):
                    results.append(r)
                    log("  run %s: %s" % (r["run"], ("error: " + r["error"]) if r["error"] else "%.0f s" % r["seconds"]))
        else:
            for w in todo:
                r = gridreplay._work(w)
                results.append(r)
                log("  run %s: %s" % (r["run"], ("error: " + r["error"]) if r["error"] else "%.0f s" % r["seconds"]))
        report[variant] = dict(found=len(found), replayed=len([r for r in results if not r["error"]]), failed=[r["run"] for r in results if r["error"]])
    return report


def read_variants(out: str) -> pd.DataFrame:
    """The metrics of every variant replayed under out, one row per variant, run, way and hold."""
    parts = []
    for name in sorted(os.listdir(out)) if os.path.isdir(out) else []:
        if name not in VARIANTS or not os.path.isdir(os.path.join(out, name)):
            continue
        m = gridreplay.aggregate(os.path.join(out, name))["metrics"]
        if len(m):
            parts.append(m.assign(variant=name))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def paired(base: pd.DataFrame, other: pd.DataFrame, way: str, hold: float, metrics=METRICS) -> dict:
    """The paired comparison of two metric tables on the runs they share: the means and the mean difference with its interval."""
    a = base[(base["way"] == way) & (base["hold"] == hold)].set_index("run")
    b = other[(other["way"] == way) & (other["hold"] == hold)].set_index("run")
    common = sorted(set(a.index) & set(b.index))
    row = dict(way=way, hold=hold, runs=len(common), run_list=",".join(str(r) for r in common))
    for m in metrics:
        if m not in a.columns or m not in b.columns:
            continue
        x, y = a.loc[common, m].astype(float), b.loc[common, m].astype(float)
        row[m + "_base"] = round(float(x.mean()), 4) if len(common) else np.nan
        row[m + "_variant"] = round(float(y.mean()), 4) if len(common) else np.nan
        d = (y - x).dropna()
        mean, lo, hi, n = mean_ci(d)
        row[m + "_diff"] = round(mean, 4) if n else np.nan
        row[m + "_diff_lo"], row[m + "_diff_hi"] = (round(lo, 4), round(hi, 4)) if n >= 2 else (np.nan, np.nan)
        row[m + "_diff_max_abs"] = round(float(d.abs().max()), 6) if n else np.nan
    return row


def aggregate(out: str, base_path: str, hold: float = 5.0, ways=WAYS, runs=None) -> dict:
    """The tables of the ablations: metrics.csv (base and variants), ablations.csv (one row per variant and way). The base rows are
    the ones of ``runs`` (the runs of the ablations, by default the 24 of ``default_runs``), whatever variants are on disk, so the
    row of the cautious rule off does not move with what is replayed."""
    variants = read_variants(out)
    base = pd.read_csv(base_path)
    base = base[base["hold"] == hold] if "hold" in base.columns else base
    runs = sorted(runs) if runs is not None else default_runs()
    base_rows = base[base["run"].isin(runs)].assign(variant="d3")
    metrics = pd.concat([base_rows, variants], ignore_index=True) if len(variants) else base_rows
    rows = []
    for variant in [v for v in VARIANTS if len(variants) and v in set(variants["variant"])]:
        part = variants[variants["variant"] == variant]
        for way in ways:
            row = paired(base_rows, part, way, hold)
            row.update(variant=variant, reference="d3 " + way)
            rows.append(row)
    # the cautious rule off: B4 against B3 on the base rows of the same runs
    if len(base_rows):
        b3 = base_rows[base_rows["way"] == "B3"].assign(way="B4")        # the same rows under the other name, so paired() lines them up
        row = paired(b3, base_rows, "B4", hold)
        row.update(variant="cautious_off", reference="d3 B3")
        rows.append(row)
    per_metric = ("_base", "_variant", "_diff", "_diff_lo", "_diff_hi", "_diff_max_abs")
    columns = ["variant", "reference", "way", "hold", "runs", "run_list"] + [m + suffix for m in METRICS for suffix in per_metric]
    table = pd.DataFrame(rows)
    table = table.reindex(columns=[c for c in columns if c in table.columns] + [c for c in table.columns if c not in columns])
    return dict(metrics=metrics, ablations=table)


def format_summary(table: pd.DataFrame, hold: float = 5.0) -> str:
    if not len(table):
        return "no variant replayed yet"
    lines = ["the ablations of the receiver side (hold %g s): the paired difference variant - base over the runs, B3 unless said" % hold,
             "%-13s %-6s %5s  %-28s %-28s %-28s %-28s" % ("variant", "way", "runs", "calibration error", "Brier", "awareness", "stale rate")]

    def cell(r, m):
        if not np.isfinite(r.get(m + "_diff", np.nan)):
            return "%-28s" % "-"
        lo, hi = r.get(m + "_diff_lo", np.nan), r.get(m + "_diff_hi", np.nan)
        band = " [%+.4f, %+.4f]" % (lo, hi) if np.isfinite(lo) else ""
        return "%-28s" % ("%.4f -> %.4f (%+.4f%s)" % (r[m + "_base"], r[m + "_variant"], r[m + "_diff"], band))

    for _, r in table.iterrows():
        if r["way"] != "B3" and r["variant"] != "cautious_off":
            continue
        lines.append("%-13s %-6s %5d  %s %s %s %s" % (r["variant"], r["way"], r["runs"], cell(r, "calibration_error"), cell(r, "brier"),
                                                      cell(r, "awareness_ratio"), cell(r, "stale_rate")))
    base = table[table["variant"] == "base"]
    if len(base):
        worst = max(float(base[m + "_diff_max_abs"].max()) for m in METRICS if m + "_diff_max_abs" in base.columns)
        lines.append("")
        same = "the same" if worst < 1e-6 else "NOT the same: check the q and the receivers"
        lines.append("the base replayed again against the rows of D3: largest difference %.2g (%s)" % (worst, same))
    lines.append("")
    lines.append("the other ways are in ablations.csv (one row per variant and way); the message configuration of the runs is in metrics.csv")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The receiver-side ablations of E4: the replay of the core grid with one setting changed, against D3.")
    ap.add_argument("root", nargs="?", default=None, help="the results folder of the core grid (holds the run folders aoc-grid-<n>)")
    ap.add_argument("--out", required=True, help="the folder of the variants (one sub-folder each) and of the tables")
    ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS), help="the variants to replay: %s (default: all but base)" % ", ".join(VARIANTS))
    ap.add_argument("--runs", default=None, help="the run numbers (default: msg etsi, seeds 0 and 1 of every density and penetration: 24 runs)")
    ap.add_argument("--q-from", default="results/d3/qfit.csv", metavar="QFIT_CSV", help="the fitted motion values of D3 (default: results/d3/qfit.csv)")
    ap.add_argument("--jobs", type=int, default=1, help="runs replayed in parallel")
    ap.add_argument("--warmup", type=float, default=gridreplay.WARM_UP, help="nothing is counted before this time (default 60 s)")
    ap.add_argument("--receivers", default="all", help="the receivers replayed per run: all (default), egos, or a number")
    ap.add_argument("--aggregate", action="store_true", help="only read the result files of --out and write the tables")
    ap.add_argument("--base", default="results/d3/metrics.csv", help="the metrics of D3 (default: results/d3/metrics.csv)")
    ap.add_argument("--hold", type=float, default=5.0, help="the hold of the comparison (default 5 s)")
    args = ap.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        print("unknown variant(s): %s (the variants are %s)" % (", ".join(unknown), ", ".join(VARIANTS)))
        return 2
    if not args.aggregate:
        if not args.root:
            print("ROOT is needed to replay (or --aggregate to read the results)")
            return 2
        if not os.path.isfile(args.q_from):
            print("the fitted motion values of D3 are not at %s (--q-from); the variants must start from the trust model of D3" % args.q_from)
            return 2
        fitted = pd.read_csv(args.q_from)
        fitted = fitted[fitted["fitted"].astype(bool) & fitted["q_fitted"].notna()] if "fitted" in fitted.columns else fitted
        q_by_class = _q_options(["%s=%r" % (r.cls, float(r.q_fitted)) for r in fitted.itertuples()])
        changed = {k: v for k, v in q_by_class.items() if Q_BY_CLASS.get(k) != v}
        print("q of D3: " + ", ".join("%s %.4g" % kv for kv in sorted(changed.items())))
        runs = parse_numbers(args.runs) if args.runs else default_runs()
        print("runs: %s" % ", ".join(str(r) for r in runs))
        try:
            report = replay(args.root, args.out, variants, runs, q_by_class, args.jobs, args.warmup, args.receivers, log=lambda m: print(m, flush=True))
        except FileNotFoundError as exc:
            print(str(exc))
            return 1
        failed = {v: r["failed"] for v, r in report.items() if r["failed"]}
        if failed:
            print("runs that failed: %s" % "; ".join("%s: %s" % (v, ", ".join(str(n) for n in f)) for v, f in failed.items()))
    if not os.path.isfile(args.base):
        print("the metrics of D3 are not at %s (--base)" % args.base)
        return 2
    runs = parse_numbers(args.runs) if args.runs else default_runs()
    tables = aggregate(args.out, args.base, args.hold, runs=runs)
    os.makedirs(args.out, exist_ok=True)
    for name, table in tables.items():
        path = os.path.join(args.out, name + ".csv")
        table.to_csv(path, index=False)
        print("written: %s (%d rows)" % (path, len(table)))
    text = format_summary(tables["ablations"], args.hold)
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
