"""Matched C4 implementation checks and conditional read audits."""

import math
from itertools import product
from statistics import fmean

import numpy as np

from bench.retention_cost import SCALED, SOURCES
from bench.retention_design import REFERENCE
from bench.retention_rows import require
from bench.retention_stats import ENDPOINTS, difference

CUTS = (
    "index",
    "unit",
    "layer",
    "position",
    "removals",
    "transfers",
    "energy_changes",
    "lower",
    "spectral",
    "projected",
    "frozen_price",
    "chosen",
    "energy",
    "frozen",
    "hindsight",
)
FORECASTS = (
    "index",
    "unit",
    "layer",
    "key",
    "value",
    "bound",
    "prediction",
    "distortion",
    "read_error",
    "read_energy",
    "added",
    "removed",
    "entered",
    "exited",
)
RATE = ("kl", "changed", "overall")


def _vector(block, key):
    text = key in ("kl", "perplexity")
    field = {"perplexity": "nll", "overall": "correct"}.get(key, key)
    n = 1 if text else 8 if key == "overall" else 4
    return np.array([r[field] / n for r in block["text" if text else "records"]])


def replication(plan, native, replica):
    name = plan.candidate
    control = REFERENCE[plan.model]
    require(set(replica) == {"dense", name, control}, "unexpected replication arm")
    for task in ("text", "records"):
        reference = replica["dense"][task]
        require(
            len(reference) == 16 and reference == native["dense"][task][:16],
            "replica population or teacher",
        )
    summary = {}
    for key in ENDPOINTS:
        result = {}
        for engine, scores in (("native", native), ("replica", replica)):
            a, b = (_vector(scores[s], key)[:16] for s in (name, control))
            effect, threshold = difference(plan, key, control, a, b)
            result[engine] = {
                "candidate": float(a.mean()),
                "control": float(b.mean()),
                "threshold": threshold,
                "surplus": float(effect.mean() - threshold),
            }
        summary[key] = result
    paired = {}
    for m in (name, control):
        t0, t1 = (_vector(z[m], "kl")[:16] for z in (native, replica))
        r0, r1 = (z[m]["records"][:16] for z in (native, replica))
        flips = {}
        for bit in ("hit", "stale", "restricted"):
            mask = bit + "_mask"
            flips[bit] = sum(
                (int(a[mask], 2) ^ int(b[mask], 2)).bit_count()
                for a, b in zip(r0, r1, strict=True)
            )
        paired[m] = {
            "mean_absolute_kl_difference": float(np.abs(t1 - t0).mean()),
            "max_absolute_kl_difference": float(np.abs(t1 - t0).max()),
            "mask_disagreements": flips,
        }
    passed = all(
        result["surplus"] > 0 for key in RATE for result in summary[key].values()
    )
    return {
        "control": control,
        "documents_per_task": 16,
        "effects": summary,
        "agreement": paired,
        "passed": passed,
    }


def _le(a, b, eps=1e-10):
    return a <= b + eps * max(1e-12, abs(b)) + 1e-14


def _pair(rows, numerator, denominator):
    """Equal document weights, retaining paired differences in the original units."""
    pairs = [(r[numerator], r[denominator]) for r in rows]
    first, second = (fmean(x) for x in zip(*pairs, strict=True))
    return {
        "mean_difference": first - second,
        "ratio_of_means": first / second if second else None,
        "lower": sum(a < b for a, b in pairs),
        "higher": sum(a > b for a, b in pairs),
        "equal": sum(a == b for a, b in pairs),
    }


def cuts(data, rows):
    from bench.ritz_audit import LAYERS, WRITES

    ids = [r["unit"] for r in data["dense"]["text"][:16]]
    expected = set(product(range(16), LAYERS, WRITES))
    by_doc = [[] for _ in ids]
    for row in rows:
        i = row["index"]
        pos = i, row["layer"], row["position"]
        require(pos in expected and ids[i] == row["unit"], "incorrect cut")
        expected.remove(pos)
        require(
            0 <= row["transfers"] <= row["removals"] <= 32
            and 0 <= row["energy_changes"] <= 32,
            "invalid transfers",
        )
        require(
            all(math.isfinite(row[k]) and row[k] >= 0 for k in CUTS[7:]), "cut costs"
        )
        require(
            _le(row["lower"], row["spectral"], 1e-6)
            and _le(row["spectral"], row["projected"], 1e-6)
            and _le(row["projected"], row["frozen_price"], 1e-6),
            "invalid price order",
        )
        require(
            _le(
                row["hindsight"],
                min(row[m] for m in ("chosen", "frozen", "energy")),
                1e-8,
            ),
            "infeasible hindsight cost",
        )
        by_doc[i].append(row)
    require(not expected, "missing cuts")
    mean = [{k: fmean(r[k] for r in group) for k in CUTS[4:]} for group in by_doc]
    return {
        "documents": len(mean),
        "cuts": sum(map(len, by_doc)),
        "means": {k: fmean(g[k] for g in mean) for k in CUTS[4:]},
        "comparisons": {
            a + "_vs_" + b: _pair(mean, a, b)
            for a, b in (
                ("projected", "frozen_price"),
                ("spectral", "projected"),
                ("chosen", "frozen"),
                ("chosen", "energy"),
                ("hindsight", "chosen"),
            )
        },
    }


def exhaustive(by_key, bits, limit):
    """Compare all 25³ field assignments, independently of the online solver."""
    keys = [sorted((i, k, v) for k, v in product(SCALED, repeat=2)) for i in SOURCES]

    def total(fn):
        a, b, c = (np.array([fn(*key) for key in source]) for source in keys)
        return a[:, None, None] + b[None, :, None] + c[None, None, :]

    mask = total(lambda i, k, v: bits[i, 0, k] + bits[i, 1, v]) <= limit
    count = int(mask.sum())
    require(count > 0, "no feasible field assignment")
    results = {}
    for label, metric in (
        ("forecast", "prediction"),
        ("realized", "distortion"),
        ("future", "read_error"),
    ):
        loss = total(lambda *key, attr=metric: by_key[key][attr])
        # Use lexicographic choices among ties, including exact gain ties.
        winner = np.argmin(np.where(mask, loss, np.inf))
        indices = np.unravel_index(winner, mask.shape)
        results[label] = tuple(keys[j][i] for j, i in enumerate(indices))
    return results, count


def interventions(rows, fields):
    """Collapse the 75 entries for one document to eight feasible interventions."""
    by_key = {(r["layer"], r["key"], r["value"]): r for r in rows}
    require(
        len(rows) == len(by_key) == 75
        and set(by_key) == set(product(SOURCES, SCALED, SCALED)),
        "invalid library",
    )
    bits = {
        (i, j, k): fields[i, role, k]["planes"]
        for i in SOURCES
        for j, role in enumerate(("key", "value"))
        for k in SCALED
    }
    ranks = {
        (i, j, k): fields[i, role, k]["rank"]
        for i in SOURCES
        for j, role in enumerate(("key", "value"))
        for k in SCALED
    }
    bound = rows[0]["bound"]
    for (i, k, v), r in by_key.items():
        ref = by_key[i, "balanced", "balanced"]
        require(
            bound == r["bound"] and ref["read_energy"] == r["read_energy"] > 0,
            "changed audit reference",
        )
        require(
            all(math.isfinite(r[name]) and r[name] >= 0 for name in FORECASTS[5:]),
            "nonfinite or negative audit cost",
        )
        for table, add, remove in (
            (bits, "added", "removed"),
            (ranks, "entered", "exited"),
        ):
            current = table[i, 0, k] + table[i, 1, v]
            target = table[i, 0, "balanced"] + table[i, 1, "balanced"]
            require(
                r[add] - r[remove] == target - current
                and r[add] <= target
                and r[remove] <= current,
                "inconsistent transfers",
            )
        require(
            r["entered"] <= r["added"] and r["exited"] <= r["removed"], "missing planes"
        )
        if k == v == "balanced":
            require(not (r["added"] or r["removed"]), "candidate changed")
        for metric in (
            "prediction",
            "distortion",
            "added",
            "removed",
            "entered",
            "exited",
        ):
            mixed = r[metric] + ref[metric]
            separate = (
                by_key[i, k, "balanced"][metric] + by_key[i, "balanced", v][metric]
            )
            require(
                math.isclose(mixed, separate, rel_tol=1e-12, abs_tol=1e-14),
                "cross-field inconsistency",
            )
    capacity = sum(bits[i, j, "balanced"] for i in SOURCES for j in (0, 1))
    energy = sum(by_key[i, "balanced", "balanced"]["read_energy"] for i in SOURCES)
    paths = {k: tuple((i, k, k) for i in SOURCES) for k in SCALED}
    best, count = exhaustive(by_key, bits, capacity)
    paths.update(best)

    def score(path):
        return {
            metric: sum(by_key[key][metric] for key in path)
            / (energy if metric == "read_error" else 1)
            for metric in (
                "read_error",
                "prediction",
                "distortion",
                "added",
                "entered",
                "exited",
            )
        }

    result = {k: score(path) for k, path in paths.items()}
    for record in result.values():
        require(_le(bound, record["prediction"]), "relaxation violated")
        for p, m in (
            ("forecast", "prediction"),
            ("realized", "distortion"),
            ("future", "read_error"),
        ):
            require(_le(result[p][m], record[m]), "infeasible minimum")
    require(
        _le(result["balanced"]["prediction"], result["constant"]["prediction"], 1e-7),
        "gain monotonicity",
    )
    return {
        "bound": bound,
        "feasible": count,
        **{
            label + "_" + k: v
            for label, entry in result.items()
            for k, v in entry.items()
        },
    }


def forecasts(data, task, rows, allocations):
    ids = [r["unit"] for r in data["dense"][task][:16]]
    by_doc = [[] for _ in ids]
    field = [{} for _ in ids]
    for r in rows:
        i = r["index"]
        require(0 <= i < len(ids) and ids[i] == r["unit"], "unexpected forecast unit")
        by_doc[i].append(r)
    for r in allocations:
        if r["index"] < len(ids):
            field[r["index"]][r["layer"], r["part"], r["method"]] = r
    docs = [interventions(a, b) for a, b in zip(by_doc, field, strict=True)]
    baseline = "balanced_read_error"
    return {
        "documents": len(docs),
        "means": {k: fmean(r[k] for r in docs) for k in docs[0]},
        "comparisons": {
            k: _pair(docs, baseline, k)
            for k in docs[0]
            if k.endswith("_read_error") and k != baseline
        },
    }
