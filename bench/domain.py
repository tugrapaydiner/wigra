"""Simultaneous contrasts for the paired transfer study on scientific papers."""

import math

import numpy as np

from .inference import intervals, score
from .suite import paper_protocol


def summarize(plan, pairs, seed, effects, *, bounded=False):
    x = np.column_stack([values for values, _ in effects.values()])
    tail = plan["alpha"] / (2 * pairs)
    bands = intervals(x, tail, plan["replicates"], plan[seed], bounded=bounded)
    results = {}
    for j, (name, (values, threshold)) in enumerate(effects.items()):
        limits = {k: v[:, j].tolist() for k, v in bands.items()}
        lo, hi = limits["envelope"]
        results[name] = {
            "mean": float(values.mean()),
            "threshold": threshold,
            "above": int((values > threshold).sum()),
            "equal": int((values == threshold).sum()),
            "direction": "above"
            if lo > threshold
            else "below"
            if hi < threshold
            else "unresolved",
            **limits,
        }
    return results


def paper_effects(tables):
    plan = paper_protocol()
    ids = plan["articles"]

    def losses(suite, method, task="", metric="nll"):
        rows = tables["paper_" + suite]
        return np.array([score(rows[i, task, method], metric) for i in ids])

    def divergence(method):
        return losses("bolt", method, "paper", "kl")

    rwkv = losses("rwkv", "adaptive16") - losses("rwkv", "causal16")
    reference = losses("adaptive", "adaptive16") - losses("causal", "causal16")
    rate = divergence("guardrate")
    guard = divergence("guarded")
    rate64 = divergence("numpyrate")
    guard64 = divergence("numpyguard")
    goal = -math.log1p(-plan["ppl_margin"])
    scale = 1 - plan["kl_margin"]
    effects = {
        "rwkv": (rwkv, goal),
        "rwkv_numpy": (reference, goal),
        "bolt": (scale * rate - guard, 0.0),
        "bolt_numpy": (scale * rate64 - guard64, 0.0),
        "kivi64": (
            losses("bolt", "guarded", "paper") - losses("bolt", "kivi64", "paper"),
            0.0,
        ),
        "rwkv_interaction": (rwkv - reference, 0.0),
        "bolt_interaction": ((rate - guard) - (rate64 - guard64), 0.0),
    }
    return {
        "units": len(ids),
        "family_coverage": 1 - plan["alpha"],
        "effects": summarize(plan, len(effects), "language_seed", effects),
    }


def reading_effects(rows):
    plan = paper_protocol()
    ids = plan["questions"]
    pairs = plan["reading"]
    output = {"units": len(ids), "family_coverage": 1 - plan["alpha"]}
    for field in ("matched", "choice_nll"):
        gains = {}
        for name, (left, right) in pairs.items():
            x = np.array(
                [rows[(i, *left)][field] - rows[(i, *right)][field] for i in ids]
            )
            gains[name] = (x if field == "matched" else -x, 0.0)
        output[field] = summarize(
            plan, 2 * len(pairs), "reading_seed", gains, bounded=field == "matched"
        )
    return output
