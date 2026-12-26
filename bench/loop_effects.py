"""Paired interventions on depth and exact hindsight ceilings for routing."""

import math
from itertools import accumulate

import numpy as np

from .inference import intervals
from .loop_cost import CODECS, DEPTH, paths

# Each pair contributes utility(left) - utility(right). Consecutive pairs
# in the last four rows form differences in differences.
EFFECTS = {
    "fold": ("guarded_fold", "guarded_stock"),
    "anchor": ("guarded_anchor", "guarded_fold"),
    "reprice": ("visits_anchor", "guarded_anchor"),
    "repeat": ("guarded_repeat", "guarded_stock"),
    "damp": ("guarded_cycle", "guarded_repeat"),
    "fold_order": ("guarded_fold", "guarded_fold_pair"),
    "cycle_order": ("guarded_cycle", "guarded_pair"),
    "damping_scale": ("guarded_cycle", "guarded_block"),
    "anchor_by_compression": (
        "guarded_anchor",
        "guarded_stock",
        "dense_stock",
        "dense_anchor",
    ),
    "cycle_by_compression": (
        "guarded_cycle",
        "guarded_stock",
        "dense_stock",
        "dense_cycle",
    ),
    "anchor_by_pricing": (
        "guarded_anchor",
        "guarded_stock",
        "guardrate_stock",
        "guardrate_anchor",
    ),
    "cycle_by_pricing": (
        "guarded_cycle",
        "guarded_stock",
        "guardrate_stock",
        "guardrate_cycle",
    ),
}
METRICS = ("bin", "file", "file_minus_bin", "text")
INFERENCE = {"alpha": 0.01, "replicates": 300_000, "seed": 912067}


def interventions(rows, papers):
    """Four outcomes per intervention, simultaneous within this family."""

    def utility(u, name, metric):
        def recall(task):
            r = rows[u, name, task]
            return r["matched"] / r["tokens"]

        if metric == "text":
            r = rows[u, name, "text"]
            return -r["nll_sum"] / r["tokens"]
        if metric == "file_minus_bin":
            return recall("file") - recall("bin")
        return recall(metric)

    out = {}
    tail = INFERENCE["alpha"] / (2 * len(EFFECTS) * len(METRICS))
    for metric in METRICS:
        # Divide by the exact support radius for bounded betting. Each
        # ordinary recall difference has radius 1. Differencing again across
        # codecs or across question types doubles that radius each time.
        radii = np.array([len(names) // 2 for names in EFFECTS.values()])
        if metric == "file_minus_bin":
            radii *= 2
        if metric == "text":
            radii[:] = 1
        x = np.array(
            [
                [
                    math.fsum(
                        utility(u, m, metric) * (-1) ** i for i, m in enumerate(names)
                    )
                    for names in EFFECTS.values()
                ]
                for u in papers
            ]
        )
        bands = intervals(
            x / radii,
            tail,
            INFERENCE["replicates"],
            INFERENCE["seed"],
            bounded=metric != "text",
        )
        result = {}
        for j, effect in enumerate(EFFECTS):
            radius = radii[j]
            estimate = x[:, j]
            result[effect] = {
                "mean": float(estimate.mean()),
                "interval": (bands["envelope"][:, j] * radius).tolist(),
                "positive": int(np.sum(estimate > 0)),
                "negative": int(np.sum(estimate < 0)),
            }
        out[metric] = result
    return out


def ceilings(rows, papers):
    """Best achievable lookup counts with labels visible at routing time.

    Use a single cache codec and no mixture of logits. A paper route chooses
    one of the nine fixed paths for eight questions of the same kind. The
    question route can choose separately for each question. Both curves
    bound causal routing among the same paths on these exact observations.
    """

    def feasible(codec, task):
        base = 0
        improvements = []
        hits = total = 0
        for u in papers:
            cheap = all_paths = 0
            best = best35 = 0
            for path in paths(codec):
                mask = int(rows[u, codec + "_" + path, task]["answers"], 2)
                count = mask.bit_count()
                if DEPTH[path][0] == 35:
                    best35 = max(best35, count)
                    cheap |= mask
                best = max(best, count)
                all_paths |= mask
            base += best35
            improvements.append(best - best35)
            hits += cheap.bit_count()
            total += all_paths.bit_count()
        curve = list(accumulate(sorted(improvements, reverse=True), initial=base))
        return {
            "questions": 8 * len(papers),
            "paper_hits_by_budget": curve,
            "question_hits_35": hits,
            "question_hits_40": total,
        }

    return {
        task: {c: feasible(c, task) for c in CODECS["ledger"] if c != "visits"}
        for task in ("bin", "file")
    }
