"""Separate, fixed-cost test of routing the last token through the Bolt core."""

import numpy as np

from .loop_cost import BRANCHES, BUDGET, HIDDEN, QUERY, resources, units

ROUTERS = ("fisher", "motion", "entropy", "margin", "stable", "lottery")
METHODS = ("stock", "cycle", *ROUTERS)
TIMED = (*METHODS, "gather")
SHUFFLE = 798123
CLOCK = {"unit": 0, "seed": 340561, "rounds": 15, "threads": 4}


def papers():
    short = {72, 74, 97, 98, 100, 196, 210, 253}
    return sorted(set(range(64, 281)) - set(units()) - short)


def check_split(data):
    from .papers import articles, paragraphs

    validation = dict(articles(data, "validation"))
    eligible = [
        i
        for i, row in validation.items()
        if i >= 64 and len("\n\n".join(paragraphs(row))) >= 8192
    ]
    current = {validation[i]["id"] for i in papers()}
    other = {validation[i]["id"] for i in validation if i not in papers()}
    other.update(row["id"] for i, row in articles(data, "test"))
    if (
        len(current) != 81
        or current & other
        or sorted(set(eligible) - set(units())) != papers()
    ):
        raise ValueError("unexpected paper split")


def permutation(unit):
    rng = np.random.default_rng([SHUFFLE, unit])
    return np.concatenate([rng.permutation(8), 8 + rng.permutation(8)])


def orders():
    rng = np.random.default_rng(CLOCK["seed"])
    for trial in range(CLOCK["rounds"] + 1):
        yield trial, [TIMED[j] for j in rng.permutation(len(TIMED))]


def charge(method):
    """Standalone product bound across 16 answers including the two probes."""
    fixed = method in ("stock", "cycle")
    s, c = (resources("ledger", name, "guarded") for name in ("stock", "cycle"))
    n = {"stock": 0, "cycle": 16}.get(method, 8)
    if method not in TIMED:
        raise ValueError("unknown depth policy")
    # The prefill, cache and known-input costs are common to either path.
    base = ((16 - n) * s["decode_products"] + n * c["decode_products"]) // 16
    probes = 0 if fixed else 2 * BRANCHES * HIDDEN * 26
    # For fixed paths use the full batch directly, without an index gather.
    compact = BRANCHES * QUERY * 512 * 2
    wide = 8 * ((512 * 256 + 1047 * 512) * 2 + HIDDEN + 8960) * 2
    return {
        "calls": 35 * BRANCHES + 5 * n,
        "encode_products": s["encode_products"],
        "decode_products": base + probes,
        "mix_coordinates": n * 10 * HIDDEN,
        "gather_bytes": 0 if fixed else (wide if method == "gather" else compact),
    }


def protocol():
    controls = ["stock", *ROUTERS[1:]]
    return {
        "papers": papers(),
        "permute_seed": SHUFFLE,
        "global_bytes": BUDGET,
        "timing": CLOCK,
        "resources": {name: charge(name) for name in TIMED},
        "primary": {
            name: {
                "method": "fisher",
                "controls": controls,
                "metric": metric,
                "task": task,
                "margin": margin,
            }
            for name, task, metric, margin in (
                ("two_hop", "file", "recall", 0.01),
                ("direct", "bin", "recall", 0.01),
                ("two_hop_loss", "file", "nll", 0.005),
            )
        },
        "inference": {"alpha": 0.01, "replicates": 250_000, "seed": 24643},
    }
