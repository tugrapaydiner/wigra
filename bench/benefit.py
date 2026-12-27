"""Estimate marginal two-path accuracy from information available before dispatch."""

import csv

import numpy as np

from .evidence import require
from .loop_cost import BUDGET, HIDDEN, units
from .route_cost import ROUTERS, SHUFFLE, charge, papers, permutation

# QASPER train is reserved for a new evaluation, never used for the fit.
OFFSET = 1_000_000
# Forty short documents and the repeated 512-token opening at row 531.
SKIP = {
    13, 21, 26, 33, 50, 74, 130, 151, 227, 272, 362, 417, 454, 467, 487, 497,
    511, 518, 525, 527, 531, 541, 568, 594, 599, 607, 616, 618, 638, 649, 667,
    687, 707, 730, 777, 819, 854, 856, 868, 872, 882,
}
HELD_OUT = [OFFSET + i for i in range(888) if i not in SKIP]
FIT = sorted(units() + papers())
TASKS = ("bin", "file")
FEATURES = (
    "fisher",
    "motion",
    "entropy",
    "margin",
    "prior_entropy",
    "prior_margin",
    "switch",
    "old_on_new",
    "new_on_old",
    "movement",
    "projected_gap",
    "projected_entropy",
)
PENALTY = 1 / 16
LEARNED = ("gain", "quota", "count")
POLICIES = ("stock", "cycle", *ROUTERS, *LEARNED)
SEED = 862055
BACKGROUND = "9af08092ee26c4f700202c1f90d1592b662926f23f3a308a10ff0a53345e37fe"


def responses(directory):
    """Paired training outcomes, in the same permuted order as the probes."""
    data = {}
    for file, group in (
        ("depth/ledger.csv", units()),
        ("routing/routing.csv", papers()),
    ):
        with (directory / file).open(newline="") as f:
            for row in csv.DictReader(f):
                method = row.get("path", row.get("method"))
                if row.get("codec", "guarded") != "guarded" or method not in (
                    "stock",
                    "cycle",
                ):
                    continue
                i, k, bits = int(row["unit"]), row["task"], row["answers"]
                require(
                    i in group
                    and k in TASKS
                    and len(bits) == 8
                    and set(bits) <= {"0", "1"},
                    "invalid fitting row",
                )
                require((i, method, k) not in data, "duplicate fitting row")
                data[i, method, k] = list(map(int, bits))
    require(len(data) == 4 * len(FIT), "missing fitting responses")
    paired = []
    for i in FIT:
        a, b = [
            np.array([data[i, m, k] for k in TASKS]).ravel() for m in ("stock", "cycle")
        ]
        paired.append((b - a)[permutation(i)])
    return np.array(paired).reshape(-1, 2, 8)


def fit(x, y):
    """Two standardized ridge fits. Fold centering and scaling into the weights."""
    require(
        x.shape == (len(FIT), 2, 8, len(FEATURES)) and y.shape == x.shape[:-1],
        "fit shapes",
    )
    weights = []
    for j in range(2):
        design = x[:, j].reshape(-1, len(FEATURES)).astype(np.float64)
        target = y[:, j].ravel().astype(np.float64)
        mean = design.mean(0)
        scale = design.std(0)
        scale[scale == 0] = 1
        z = (design - mean) / scale
        offset = target.mean()
        penalty = PENALTY * len(z) * np.eye(z.shape[1])
        slope = np.linalg.solve(z.T @ z + penalty, z.T @ (target - offset)) / scale
        weights.append(np.r_[slope, offset - mean @ slope])
    result = np.array(weights)
    require(np.isfinite(result).all(), "nonfinite fit")
    return result


def predict(x, weights):
    """A conditional gain score, with no post-dispatch features."""
    return (x * weights[:, None, :-1]).sum(axis=-1) + weights[:, None, -1]


def rank(score):
    # The first four ranks get the long path. Break ties in permuted order.
    return np.argsort(np.argsort(-score, axis=-1, kind="stable"), axis=-1)


def decisions(name, x, weights):
    if name in LEARNED:
        value = predict(x, weights)
        top = rank(value) < 4
        if name == "quota":
            return top
        take = top & (value > 0)
        if name == "count":
            return np.arange(8) < take.sum(axis=-1, keepdims=True)
        return take
    if name in ("stock", "cycle", "lottery"):
        n = {"stock": 0, "cycle": 8, "lottery": 4}[name]
        return np.broadcast_to(np.arange(8) < n, x.shape[:-1])
    score = -x[..., 0] if name == "stable" else x[..., FEATURES.index(name)]
    return rank(score) < 4


def cost(name, n):
    """Full batch including suffix priming, with n of 16 long branches."""
    fixed = name in ("stock", "cycle")
    require(name in POLICIES and 0 <= n <= 16, "invalid depth choice")
    if fixed:
        require(n == (16 if name == "cycle" else 0), "fixed path")
        return dict(**charge(name), policy_bytes=0)
    require(n <= 8 and (n == 8 or name in ("gain", "count")), "extra pass budget")
    s, c = (charge(m)["decode_products"] for m in ("stock", "cycle"))
    shared = charge("fisher")
    extra = len(FEATURES) if name in LEARNED else 0
    return {
        "calls": 560 + 5 * n,
        "encode_products": shared["encode_products"],
        "decode_products": s + n * ((c - s) // 16) + 2 * 16 * 26 * HIDDEN + 16 * extra,
        "mix_coordinates": 10 * HIDDEN * n,
        "gather_bytes": shared["gather_bytes"] if n else 0,
        "policy_bytes": 2 * (extra + 1) * 8 if extra else 0,
    }


def orders():
    rng = np.random.default_rng(SEED)
    for i in range(32):
        yield i, [POLICIES[j] for j in rng.permutation(len(POLICIES))]


def protocol():
    earlier = ["stock", *ROUTERS[1:]]
    against = {
        "replication": ("fisher", earlier),
        "benefit": ("gain", ["stock", *ROUTERS, "quota", "count"]),
    }
    return {
        "fit": FIT,
        "test": HELD_OUT,
        "train_parquet": BACKGROUND,
        "features": list(FEATURES),
        "penalty": PENALTY,
        "permute_seed": SHUFFLE,
        "timing": {
            "validation": list(range(32)),
            "warmup": 0,
            "seed": SEED,
            "threads": 4,
        },
        "prefix_bytes": BUDGET,
        "cap": cost("gain", 8),
        "primary": {
            k: {
                "method": m,
                "metric": "recall",
                "task": "file",
                "controls": controls,
                "margin": 0.01,
            }
            for k, (m, controls) in against.items()
        },
        "inference": {"alpha": 0.01, "replicates": 300_000, "seed": 775631},
    }


def read_features(path, group):
    """Read the 16 pre-dispatch feature vectors in original permuted batch order."""
    with path.open(newline="") as f:
        table = csv.DictReader(f, strict=True)
        require(
            table.fieldnames == ["unit", "task", "row", *FEATURES], "feature columns"
        )
        x = np.empty((len(group), 2, 8, len(FEATURES)), dtype=np.float32)
        for i, u in enumerate(group):
            for task, label in enumerate(TASKS):
                for j in range(8):
                    r = next(table, None)
                    require(
                        r
                        and None not in r
                        and r["unit"] == str(u)
                        and r["task"] == label
                        and r["row"] == str(j),
                        "missing or out-of-order probe",
                    )
                    x[i, task, j] = [float(r[k]) for k in FEATURES]
        require(next(table, None) is None, "surplus probes")
    require(np.isfinite(x).all(), "nonfinite probe")
    a, b, h, g, ph, pg, s, u, v, change, gap, end = np.moveaxis(x, -1, 0)
    for p in (u, v):
        require(((0 <= p) & (p <= 1)).all(), "probe probability")
    for m in (g, pg):
        require(((-1 <= m) & (m <= 0)).all(), "probability margin")
    for e in (h, ph, end):
        require(((0 <= e) & (e <= np.log(26) + 1e-5)).all(), "entropy")
    for var in (a, b):
        require(((var >= 0) & (var <= 3601)).all(), "movement variance")
    require(
        ((s == 0) | (s == 1)).all()
        and (abs(change) <= 120).all()
        and (abs(gap) <= 180).all(),
        "score bounds",
    )
    return x
