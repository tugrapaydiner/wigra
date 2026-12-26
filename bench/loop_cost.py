"""Resource accounting for the Bolt shared-KV depth experiment."""

import numpy as np

from .loop_tasks import LENGTH, SEED, TAIL

# (decoder calls, distinct blocks, mixtures per scored position, gate)
DEPTH = {
    "stock": (35, 35, 0, False),
    "fold": (35, 30, 0, False),
    "fold_pair": (35, 30, 0, False),
    "anchor": (35, 30, 1, True),
    "anchor_pair": (35, 30, 1, True),
    "repeat": (40, 35, 0, False),
    "block": (40, 35, 2, False),
    "cycle": (40, 35, 10, False),
    "pair": (40, 35, 10, False),
}
CODECS = {
    task: ("dense", "guarded", "guardrate", kivi, "visits")
    for task, kivi in (("ledger", "kivi32"), ("text", "kivi64"))
}
BUDGET = 3 * 2 * LENGTH * 512 * 25 // 64
DIRECTIONS = ("guarded", "guardrate", "visits")
HIDDEN = 1536
QUERY = 23
BRANCHES = 16
# Linear map sizes per decoder. Attention products are charged separately.
WEIGHTS = (36_175_872, 43_253_760, 63_700_992, 69_992_448)


def paths(codec):
    if codec == "visits":
        return ("fold", "fold_pair", "anchor", "anchor_pair")
    return tuple(DEPTH)


def weight_count(i):
    return WEIGHTS[2 * int(i >= 15) + int(i % 5 == 4)]


def units():
    # All validation papers from index 64 with 8192 body characters.
    short = {72, 74, 97, 98, 100, 196, 210, 253}
    pool = sorted(set(range(64, 281)) - short)
    return sorted(map(int, np.random.default_rng(SEED).permutation(pool)[:128]))


def check_tower(model):
    from wigra.loop import PATHS

    if set(PATHS) != set(DEPTH):
        raise ValueError("different depth schedules")
    for name, path in PATHS.items():
        seq = path.schedule
        mixes = len(path.groups) if path.damped else int(path.anchored)
        if (len(seq), len(set(seq)), mixes, path.anchored) != DEPTH[name]:
            raise ValueError("unexpected depth costs")
        if path.folded != (name in paths("visits")):
            raise ValueError("unexpected schedule for folded probes")
        if seq[:20] != tuple(range(20)):
            raise ValueError("unexpected prelude")
        if (
            any(i < 20 for i in seq[20:])
            or sum(i % 5 == 4 for i in seq) != len(seq) // 5
        ):
            raise ValueError("changed global attention count")
    for i, layer in enumerate(model.model.layers):
        total = sum(w.numel() for w in layer.parameters() if w.ndim == 2)
        if total != weight_count(i):
            raise ValueError("unexpected layer size")
    if model.model.per_layer_model_projection.weight.shape != (8960, HIDDEN):
        raise ValueError("unexpected token projection")
    if model.lm_head.weight.shape != (262144, HIDDEN):
        raise ValueError("unexpected vocabulary")


def state_bytes(global_bytes, batch, steps):
    local = 12 * 511 * 2 * 256 * 2
    tail = (12 * 256 + 3 * 512) * 2 * 2 * batch * steps
    return local + global_bytes + tail


def resources(task, name, codec):
    """Rectangular upper bounds on forward matrix products per whole sample.

    Account for each path as a standalone run, even when a prelude is
    shared for evaluation. Exclude the common dense prompt pass. Mixing
    coordinates are counted separately from matrix multiplications.
    """
    layers, distinct, mix, anchored = DEPTH[name]
    if codec not in CODECS[task] or name not in paths(codec):
        raise ValueError("unsupported codec or schedule")
    transformed = codec in DIRECTIONS
    rebuild = 6 * LENGTH * 512 * 512 if transformed else 0
    # Charge the same live-query envelope to all direction codecs.
    encode = rebuild + 16 * 56 * (4 * LENGTH * 512 + 512**2 + 512) if transformed else 0

    def call(schedule, batch, seen, n):
        products = HIDDEN * 8960
        for i in schedule:
            width = 512 if i % 5 == 4 else 256
            context = (LENGTH + seen if width == 512 else 511) + n
            products += weight_count(i) + 2 * 8 * width * context
        return batch * n * products + rebuild

    # In the shared part, cost depends only on the two attention
    # counts, established above. Use the canonical four-to-one order.
    if task == "ledger":
        prefix = call(range(15), BRANCHES, 0, QUERY - 1)
        decode = prefix + call(range(layers), BRANCHES, QUERY - 1, 1)
        scored, vocab = BRANCHES, 26
    elif task == "text":
        decode = call(range(layers), 1, 0, TAIL)
        scored, vocab = TAIL, 262144
    else:
        raise ValueError("unknown depth workload")
    return {
        "layers": layers,
        "distinct": distinct,
        "gate_bytes": 4 * HIDDEN * int(anchored),
        "encode_products": encode,
        "decode_products": decode + scored * HIDDEN * vocab,
        "mix_coordinates": mix * scored * HIDDEN,
    }


def methods(task, *, cap=40, dense=True):
    return [
        (codec, path)
        for codec in CODECS[task]
        if dense or codec != "dense"
        for path in paths(codec)
        if DEPTH[path][0] <= cap
    ]


def protocol():
    """Separate follow-up family. All eligible alternative schedules compete."""
    primary = {}
    for cap, target in ((35, "visits_anchor"), (40, "guarded_cycle")):
        for task, metric, margin in (
            ("ledger", "recall", 0.01),
            ("text", "nll", 0.005),
        ):
            controls = [f"{c}_{p}" for c, p in methods(task, cap=cap, dense=False)]
            controls.remove(target)
            label = "file" if task == "ledger" else "text"
            primary[f"{label}_{cap}"] = {
                "task": label,
                "method": target,
                "controls": controls,
                "metric": metric,
                "margin": margin,
            }
    return {
        "papers": units(),
        "target_overlap_papers": [168, 179],
        "replica_papers": units()[::16],
        "seed": SEED,
        "length": LENGTH,
        "global_bytes": BUDGET,
        "timing": TIMING,
        "calibration": {"articles": 12, "tokens": 128},
        "primary": primary,
        "inference": {"alpha": 0.01, "replicates": 500_000, "seed": 685807},
    }


TIMING = {"paper": 0, "threads": 4, "rounds": 15, "seed": 364039}


def orders():
    """One warm-up then independent permutations of fixed-input stages."""
    codecs = CODECS["ledger"]
    jobs = [
        ("prefill", "dense", ""),
        *(("encode", c, "") for c in codecs if c != "dense"),
        *(("prime", c, "") for c in codecs),
        ("full", "guarded", "stock"),
        *(("answer", c, p) for c, p in methods("ledger")),
    ]
    rng = np.random.default_rng(TIMING["seed"])
    for trial in range(TIMING["rounds"] + 1):
        yield trial, [jobs[i] for i in rng.permutation(len(jobs))]
