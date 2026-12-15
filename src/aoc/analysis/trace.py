"""The belief of one vehicle in one true object over time."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..fusion.alignment import align
from ..fusion.association import associate
from ..fusion.bba import build_evidence
from ..fusion.combination import fuse, group_truth
from ..fusion.discounting import discount_evidence, reliability
from ..fusion.kinematics import fuse_states
from ..fusion.replay import Run
from .metrics import WAYS, EvaluationModel

COLUMNS = ["t", "way", "bel", "pl", "n_local", "n_new", "n_known", "groups", "age_last_local"]


def without_v2x(run: Run) -> Run:
    """The same run without the CPM rows: what the vehicles know from their own sensors."""
    is_v2x = (run.obs["src"] == "v2x").to_numpy(dtype=bool, na_value=False)
    return replace(run, obs=run.obs[~is_v2x])


def _trust_of(model: EvaluationModel, run: Run) -> dict:
    base = model.trust.for_run(run)
    return {"B0": replace(base, law="full_trust"), "B1": replace(base, law="cutoff"), "B3": base, "B4": base}


def _combination_of(model: EvaluationModel) -> dict:
    return {
        "B0": replace(model.combination, cpm_rule="conjunctive"),
        "B1": replace(model.combination, cpm_rule="conjunctive"),
        "B3": model.combination,
        "B4": replace(model.combination, cpm_rule="conjunctive"),
    }


def belief_trace(
    run: Run,
    ego: str,
    target: str,
    model: EvaluationModel | None = None,
    ways: tuple = ("B0", "B1", "B3"),
    local_only: bool = False,
    t_start: float | None = None,
    t_end: float | None = None,
) -> pd.DataFrame:
    """The belief of ``ego`` in the true object ``target`` at every tick, for the given ways; ``local_only`` takes the
    CPM rows out and ages the last own report when the sensors miss the object.
    """
    model = model or EvaluationModel()
    unknown = [w for w in ways if w not in WAYS or w == "B2"]
    if unknown:
        raise ValueError("the ways must be among B0, B1, B3, B4 (not %s)" % ", ".join(unknown))
    source = without_v2x(run) if local_only else run
    trust = _trust_of(model, source)
    combination = _combination_of(model)
    rows = []
    last_local: pd.DataFrame | None = None  # the last own rows about the target, for the local-only memory
    for tick in source.replay(ego, period=model.period, hold=model.hold, t_end=t_end):
        if tick.ego_state is None:
            continue
        local_about = tick.local[(tick.local["gt_match_id"] == target).to_numpy(dtype=bool, na_value=False)]
        n_local = int(len(local_about))
        if n_local:
            last_local = local_about.copy()
        if t_start is not None and tick.t < t_start - 1e-9:
            continue
        n_new = int((tick.v2x_new["gt_match_id"] == target).sum())
        n_known = int((tick.v2x["gt_match_id"] == target).sum())
        age_last = np.nan if last_local is None else float(tick.t - float(last_local["t_meas"].max()))
        found: dict = {}
        aligned = align(tick) if len(tick.local) or len(tick.v2x) else None
        if aligned is not None and len(aligned):
            groups = associate(aligned, model.association)
            evidence = build_evidence(aligned.objects, model.evidence)
            states = fuse_states(aligned, groups, model.kinematics)
            chosen, agree = group_truth(states, aligned.objects)
            mine = [k for k, name in enumerate(chosen) if name == target and agree[k]]
            if mine:
                for way in ways:
                    fused = fuse(
                        aligned.objects,
                        groups,
                        discount_evidence(evidence, aligned.objects, trust[way]),
                        combination[way],
                    )
                    bel = fused.objects["bel_exists"].to_numpy(dtype=float)[mine]
                    pl = fused.objects["pl_exists"].to_numpy(dtype=float)[mine]
                    best = int(np.argmax(bel))
                    found[way] = (float(bel[best]), float(pl[best]), len(mine))
        remembered = local_only and last_local is not None and (model.hold is None or age_last <= model.hold + 1e-9)
        for way in ways:
            if way in found:
                bel, pl, n_groups = found[way]
            elif remembered:
                bel, pl = remembered_belief(last_local, tick.t, trust[way], combination[way], model)
                n_groups = 0
            else:
                bel, pl, n_groups = np.nan, np.nan, 0
            rows.append(
                dict(
                    t=tick.t,
                    way=way,
                    bel=bel,
                    pl=pl,
                    n_local=n_local,
                    n_new=n_new,
                    n_known=n_known,
                    groups=n_groups,
                    age_last_local=age_last,
                )
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def remembered_belief(
    last_local: pd.DataFrame, t: float, trust, combination, model: EvaluationModel
) -> tuple[float, float]:
    """The belief and plausibility of the last own rows about an object, aged to time ``t``: fused as at the detection,
    then discounted once by the age they have now.
    """
    evidence = build_evidence(last_local, model.evidence)
    trusted = discount_evidence(evidence, last_local, trust)
    fused = fuse(last_local, np.zeros(len(last_local), dtype=int), trusted, combination)
    bel0, pl0 = float(fused.objects["bel_exists"].iloc[0]), float(fused.objects["pl_exists"].iloc[0])
    aged = last_local.assign(age_now=t - last_local["t_meas"].to_numpy(dtype=float))
    then = reliability(last_local, trust)
    now = reliability(aged, trust)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = float(np.nanmax(np.where(then > 0, now / then, 0.0)))
    return bel0 * min(1.0, factor), pl0


def both_views(
    run: Run,
    ego: str,
    target: str,
    model: EvaluationModel | None = None,
    ways: tuple = ("B0", "B1", "B3"),
    t_start: float | None = None,
    t_end: float | None = None,
) -> pd.DataFrame:
    """The trace with V2X and the trace with the own sensors only, in one table with a column ``view``."""
    with_v2x = belief_trace(run, ego, target, model, ways, local_only=False, t_start=t_start, t_end=t_end).assign(
        view="with V2X"
    )
    own = belief_trace(run, ego, target, model, ways, local_only=True, t_start=t_start, t_end=t_end).assign(
        view="own sensors"
    )
    return pd.concat([with_v2x, own], ignore_index=True)
