"""Paired document contrasts for the C4 continuations and corrections."""

from dataclasses import dataclass
from math import exp, log, log1p

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

# One family per checkpoint. A union bound covers the two checkpoints
# even when their document samples coincide.
FAMILY_ERROR = 0.025
DRAWS = 400000
SEED = 6751927
ENDPOINTS = ("kl", "perplexity", "changed", "overall", "unchanged", "stale")
RECALL = ("changed", "overall", "unchanged", "stale")
COUNTS = {"text": 192, "records": 128}


@dataclass(frozen=True)
class Plan:
    model: str
    candidate: str
    previous: tuple[str, ...]
    fixed: tuple[str, ...]
    ablations: tuple[str, ...]

    def __post_init__(self):
        if self.model not in ("rwkv", "bolt") or not self.previous or not self.fixed:
            raise ValueError("expected reference and same-architecture controls")
        labels = ("dense", self.candidate, *self.controls)
        if len(labels) != len(set(labels)):
            raise ValueError("overlapping method groups")

    @property
    def controls(self):
        return self.previous + self.fixed + self.ablations

    def kl_margin(self, name):
        if name in self.previous:
            return 0.05
        if name in self.fixed:
            return 0.02
        if name in self.ablations:
            return 0.0
        raise ValueError("unexpected comparator")


def _lower(x, tail):
    """Invert a uniform mixture of fixed betting fractions on [0, 1]."""
    low, high = 0.0, float(x.mean())
    if high == 0.0:
        return 0.0
    fractions = np.r_[1.0, 0.75, np.exp2(-np.arange(1, 11, dtype=float))][:, None]
    threshold = log(len(fractions) / tail)
    with np.errstate(divide="ignore"):
        for _ in range(60):
            mid = (low + high) * 0.5
            logs = np.log((1.0 - fractions) + fractions * x[None, :] / mid)
            if logsumexp(logs.sum(1)) >= threshold:
                low = mid
            else:
                high = mid
    return low


def bounded(x, tail):
    """Finite-sample sensitivity interval for differences of rates in [-1,1]."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.abs(x) <= 1) or not 0 < tail < 0.5:
        raise ValueError("invalid bounded sample")
    return np.array(
        [2 * _lower(0.5 + 0.5 * x, tail) - 1, 1 - 2 * _lower(0.5 - 0.5 * x, tail)]
    )


def discrete(x, denominator):
    """Paired percentile endpoints by exact powering of a histogram."""
    n = len(x)
    scaled = x * 8
    if n < 1 or denominator < 3 or not np.array_equal(scaled, np.rint(scaled)):
        raise ValueError("expected rate differences in eighths")
    if np.max(np.abs(scaled)) > 8:
        raise ValueError("invalid rate difference")
    first = int(scaled.min())
    hist = np.bincount(scaled.astype(int) - first)
    total = n**n
    # Every coefficient of the nth power is at most n**n. Use whole
    # bytes so that no carry crosses buckets and decoding is linear.
    width = (total.bit_length() + 7) // 8
    poly = sum(int(c) << (8 * width * j) for j, c in enumerate(hist))
    raw = (poly**n).to_bytes(width * ((len(hist) - 1) * n + 1), "little")
    boundaries = (total, (denominator - 1) * total)
    cdf, result = 0, []
    for start in range(0, len(raw), width):
        cdf += int.from_bytes(raw[start : start + width], "little")
        while len(result) < 2 and cdf * denominator >= boundaries[len(result)]:
            result.append((n * first + start // width) / (8 * n))
    if cdf != total or len(result) != 2:
        raise ArithmeticError("incomplete resampling law")
    return result


def envelope(x, ends, tail):
    half = t.isf(tail, len(x) - 1) * x.std(axis=0, ddof=1) / len(x) ** 0.5
    means = x.mean(0)
    return np.stack(
        [np.minimum(means - half, ends[0]), np.maximum(means + half, ends[1])],
        axis=1,
    )


def bootstrap(x, tail, seed, draws=DRAWS):
    """Jointly resample document rows, then take each contrast's outer tails."""
    n, cols = x.shape
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, cols))
    batch = 2048
    for start in range(0, draws, batch):
        z = samples[start : start + batch]
        idx = rng.integers(n, size=(len(z), n))
        idx += np.arange(len(z))[:, None] * n
        weights = np.bincount(idx.ravel(), minlength=n * len(z)).reshape(-1, n)
        z[:] = (weights @ x) / n
    ends = np.quantile(samples, [tail, 1 - tail], axis=0, method="linear")
    return envelope(x, ends, tail)


def endpoints(rows):
    """Read canonical, validated rows for a single method in index order."""

    def values(task, column):
        return np.array([float(row[column]) for row in rows[task]])

    answer = {
        "kl": values("text", "kl"),
        "perplexity": values("text", "nll"),
        "changed": values("records", "changed") / 4,
        "overall": values("records", "correct") / 8,
        "unchanged": values("records", "unchanged") / 4,
        "stale": values("records", "stale") / 4,
    }
    if any(
        len(answer[key]) != COUNTS["records" if key in RECALL else "text"]
        or not np.isfinite(answer[key]).all()
        for key in ENDPOINTS
    ):
        raise ValueError("incomplete or non-finite scores")
    return answer


def difference(plan, key, name, candidate, control):
    """Return the signed effect per document and the required threshold."""
    if key == "kl":
        return (1 - plan.kl_margin(name)) * control - candidate, 0.0
    if key == "perplexity":
        return control - candidate, -log1p(0.005)
    if key == "stale":
        return control - candidate, -0.01
    if key == "unchanged":
        return candidate - control, -0.01
    return candidate - control, 0.01


def classify(effect):
    if effect[0] > 0:
        return "cleared"
    if effect[1] < 0:
        return "excluded"
    return "unresolved"


def analyze(plan, records):
    """Separate the quality decisions from independently measured service time."""
    if set(records) != {"dense", plan.candidate, *plan.controls}:
        raise ValueError("incorrect method set")
    series = {name: endpoints(rows) for name, rows in records.items()}
    primary = series[plan.candidate]
    controls = sorted(plan.controls)
    m = len(controls) * len(ENDPOINTS)
    denominator = 80 * m
    tail = 1.0 / denominator
    if not np.isclose(2 * m * tail, FAMILY_ERROR):
        raise ArithmeticError("incorrect tail probability")
    results = {}
    for j, task in enumerate(COUNTS):
        pairs = []
        data = []
        for key in ENDPOINTS:
            if (task == "records") != (key in RECALL):
                continue
            for name in controls:
                sample, target = difference(
                    plan, key, name, primary[key], series[name][key]
                )
                pairs.append((key, name, target))
                data.append(sample)
        matrix = np.stack(data, 1)
        if task == "records":
            quantiles = np.array([discrete(a, denominator) for a in data]).T
            ci = envelope(matrix, quantiles, tail)
        else:
            ci = bootstrap(matrix, tail, [SEED, j])
        for column, ((key, name, target), sample, limits) in enumerate(
            zip(pairs, data, ci, strict=True)
        ):
            entry = {"mean": float(sample.mean()), "threshold": target}
            if key in RECALL:
                entry["exact_bootstrap"] = quantiles[:, column].tolist()
                robust = bounded(sample, tail)
                entry["bounded"] = robust.tolist()
                limits = np.clip(limits, -1, 1)
                if np.ptp(sample) == 0:
                    limits = robust
            elif np.ptp(sample) == 0:
                raise ArithmeticError("constant unbounded contrast")
            entry["interval"] = limits.tolist()
            entry["decision"] = classify(limits - target)
            results.setdefault(key, {})[name] = entry
    if sum(map(len, results.values())) != m:
        raise ArithmeticError("incorrect comparison count")
    summary = {}
    for key in ENDPOINTS:
        if key == "stale":
            # A model that seldom gives any letter can have zero stale hits.
            # Compare with the best model at answering corrected keys.
            chosen = [summary["changed"]["best_mean"]]
        else:
            chosen = controls
        sign = -1 if key in ("changed", "overall", "unchanged") else 1
        best = min(chosen, key=lambda name: (sign * series[name][key].mean(), name))
        group = [results[key][name] for name in chosen]
        estimates = np.array([r["mean"] - r["threshold"] for r in group])
        limits = np.array(
            [np.array(r["interval"]) - r["threshold"] for r in group]
        ).min(0)
        entry = {
            "best_mean": best,
            "limiting_control": chosen[int(estimates.argmin())],
            "minimum_surplus": float(estimates.min()),
            "interval": limits.tolist(),
            "decision": classify(limits),
        }
        if key in RECALL:
            conservative = np.array(
                [np.array(r["bounded"]) - r["threshold"] for r in group]
            ).min(0)
            entry["bounded"] = conservative.tolist()
            entry["bounded_decision"] = classify(conservative)
        summary[key] = entry
    means = {
        k: {key: float(raw.mean()) for key, raw in v.items()} for k, v in series.items()
    }
    for values in means.values():
        values["nll"] = values["perplexity"]
        values["perplexity"] = exp(values["nll"])
    return {
        "family_error": FAMILY_ERROR,
        "comparisons": m,
        "draws": DRAWS,
        "means": means,
        "contrasts": results,
        "quality": summary,
    }
