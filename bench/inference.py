"""Primary paired contrasts and simultaneous intervals for the frozen study."""

import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom, t

from .evidence import dimensions, require


def betting_lower(x, tail):
    """Invert a mixture of fixed nonnegative bets against E[x] <= mu.

    Independent rows, one column per contrast, support [-1, 1]. For each
    fraction f in (0, 1] the product over rows of 1 + f*(x-mu)/(1+mu)
    has expectation at most one under the null. The equally weighted
    mixture is monotone decreasing in mu. Apply Markov's inequality once
    to that mixture and invert, retaining the conservative endpoint.
    """
    require(np.max(np.abs(x)) <= 1 and 0 < tail < 1, "invalid bounded contrast")
    low, high = -np.ones(x.shape[1]), np.ones(x.shape[1])
    fractions = np.arange(1, 17)[:, None, None] / 16
    numer = fractions * (1 + x)
    target = math.log(16 / tail)
    with np.errstate(divide="ignore"):
        for _ in range(50):
            mu = (low + high) * 0.5
            log_product = np.log((1 - fractions) + numer / (1 + mu)).sum(axis=1)
            reject = logsumexp(log_product, axis=0) >= target
            low = np.where(reject, mu, low)
            high = np.where(reject, high, mu)
    return low


def intervals(x, tail, replicates, seed, *, bounded):
    """Return lower and upper confidence limits for each column mean."""
    return _resample(x, tail, replicates, seed, bounded=bounded)[0]


def _resample(x, tail, replicates, seed, *, bounded):
    require(
        0 < tail < 0.5 and x.ndim == 2 and np.isfinite(x).all(),
        "invalid interval inputs",
    )
    n, k = x.shape
    require(n > 1 and replicates * tail >= 20, "too few samples or bootstrap draws")
    mean = x.mean(0)
    width = t.isf(tail, n - 1) * x.std(0, ddof=1) / np.sqrt(n)
    bands = {"t": np.stack((mean - width, mean + width))}
    # Multinomial weights resample entire units, preserving pairing across
    # controls and all observations within a unit.
    boot = np.empty((replicates, k))
    rng = np.random.default_rng(seed)
    for start in range(0, replicates, 2048):
        block = boot[start : start + 2048]
        weights = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
        block[:] = weights @ x / n
    bands["bootstrap"] = np.quantile(boot, [tail, 1 - tail], axis=0, method="linear")
    if bounded:
        bands["betting"] = np.stack((betting_lower(x, tail), -betting_lower(-x, tail)))
    all_limits = np.stack(list(bands.values()))
    bands["envelope"] = np.stack((all_limits[:, 0].min(0), all_limits[:, 1].max(0)))
    return bands, boot


def loss_reduction(control, live, tail, replicates, seed):
    """Compare a ratio of pooled losses with an equal-weight article mean."""
    control = np.asarray(control, dtype=float)
    live = np.asarray(live, dtype=float)
    require(
        control.ndim == 1
        and live.shape == control.shape
        and np.all(control > 0)
        and np.all(live >= 0),
        "relative loss requires positive reference losses",
    )
    gain = control - live
    article = gain / control
    bands, boot = _resample(
        np.column_stack((article, gain, control)), tail, replicates, seed, bounded=False
    )
    percentile = np.quantile(boot[:, 1] / boot[:, 2], [tail, 1 - tail])
    pooled = gain.sum() / control.sum()
    omitted = (gain.sum() - gain) / (control.sum() - control)

    # Fieller inversion about the fitted ratio. Write the trial ratio as
    # pooled + u and standardize by the mean control loss. The paired t
    # acceptance set is (1 - Vxx) u^2 + 2 Vxe u - Vee <= 0.
    n = len(control)
    x = control / control.mean()
    e = gain / control.mean() - pooled * x
    cov = np.cov(x, e) * (t.isf(tail, n - 1) ** 2 / n)
    a, b, c = 1 - cov[0, 0], cov[0, 1], cov[1, 1]
    fieller = envelope = None
    if a > 0:
        width = math.sqrt(b * b + a * c)
        fieller = [pooled - (b + width) / a, pooled + (width - b) / a]
        envelope = [min(fieller[0], percentile[0]), max(fieller[1], percentile[1])]
    return {
        "control_sum": float(control.sum()),
        "pooled": float(pooled),
        "fieller": fieller,
        "bootstrap": percentile.tolist(),
        "pooled_interval": envelope,
        "omit_one": [float(omitted.min()), float(omitted.max())],
        "article_mean": float(article.mean()),
        "article_interval": bands["envelope"][:, 0].tolist(),
        "articles_improved": int((gain > 0).sum()),
    }


def simulation_range(draws, bands, tail, pairs, threshold):
    """Simultaneous 99% ranges for the limits with infinitely many resamples.

    These are conditional on the observed units. For the lower quantile,
    the number of draws strictly below that quantile is dominated by a
    Binomial(n, tail). The number at or below it dominates that binomial.
    Reflect the indices for the upper quantile. Ties are allowed.
    """
    n = len(draws)
    error = 0.01 / (4 * pairs)
    lo = int(binom.ppf(error, n, tail))
    hi = int(binom.isf(error, n, tail)) + 1
    require(1 <= lo <= hi <= n, "insufficient resampling precision")
    positions = [lo - 1, hi - 1, n - hi, n - lo]
    draws.partition(positions, axis=0)
    low, high = np.split(draws[positions], 2)
    for name in ("t", "betting"):
        if name in bands:
            low = np.minimum(low, bands[name][0])
            high = np.maximum(high, bands[name][1])
    low, high = low.min(1), high.min(1)
    if low[0] > threshold:
        status = "passes"
    elif high[1] < threshold:
        status = "refuted"
    elif low[1] <= threshold <= high[0]:
        status = "unresolved"
    else:
        status = "sensitive"
    return {
        "draws": n,
        "lower_quantile_order_indices": [lo, hi],
        "minimum_lower_limit": low.tolist(),
        "minimum_upper_limit": high.tolist(),
        "quality_over_range": status,
    }


def score(row, metric):
    if metric == "recall":
        return (
            row["hits"] / row["probes"]
            if "hits" in row
            else row["matched"] / row["tokens"]
        )
    return row[metric + "_sum"] / row["tokens"]


def matrix(rows, spec, methods, metric):
    units, strata, _ = dimensions(spec)
    return np.array(
        [
            [[score(rows[u, s, m], metric) for m in methods] for s in strata]
            for u in units
        ]
    ).mean(1)


def contrasts(values, endpoint):
    target, controls = values[:, :1], values[:, 1:]
    metric, margin = endpoint["metric"], endpoint["margin"]
    if metric == "recall":
        return target - controls, margin
    if metric == "nll":
        return controls - target, -math.log1p(-margin)
    if metric == "kl":
        return (1 - margin) * controls - target, 0.0
    raise ValueError("unsupported metric")


def service(rows, method):
    costs = [
        (r["prefill_ns"] + r["encode_ns"] + sum(r["step_ns"])) / len(r["step_ns"])
        for r in rows.values()
        if r["method"] == method
    ]
    return float(np.median(costs))


def median_band(x, tail):
    """Distribution-free order interval for a common population median."""
    sample = np.sort(x, axis=0)
    n = len(sample)
    indices = np.arange(n // 2)
    eligible = indices[binom.cdf(indices, n, 0.5) <= tail]
    require(len(eligible) > 0, "too few units for a finite median interval")
    i = int(eligible[-1])
    return sample[[i, -1 - i]]


def sensitivity(x, controls, tail, threshold):
    """Secondary checks only. The decision uses full-sample mean effects."""
    bands = median_band(x, tail)
    means_without = ((x.sum(0) - x) / (len(x) - 1)).min(1)
    return {
        "minimum_median_interval": bands.min(1).tolist(),
        "leave_one_out_minimum_range": [
            float(means_without.min()),
            float(means_without.max()),
        ],
        "controls": {
            m: {
                "median": float(np.median(x[:, j])),
                "median_interval": bands[:, j].tolist(),
                "above_margin": int((x[:, j] > threshold).sum()),
                "at_margin": int((x[:, j] == threshold).sum()),
            }
            for j, m in enumerate(controls)
        },
    }


def paired_time(rows, target, control):
    """Median of within-round service ratios, a descriptive timing measure."""
    pairs = {}
    for r in rows.values():
        m = r["method"]
        if m in (target, control):
            cost = r["prefill_ns"] + r["encode_ns"] + sum(r["step_ns"])
            pairs.setdefault(r["trial"], {})[m] = cost / len(r["step_ns"])
    ratios = np.array([r[target] / r[control] for r in pairs.values()])
    return {
        "paired_rounds": len(ratios),
        "median_paired_ratio": float(np.median(ratios)),
        "median_paired_interval_95": median_band(ratios, 0.025).tolist(),
    }


def assess(plan, name, rows, timing=None):
    endpoint = plan["primary"][name]
    methods = [endpoint["method"], *endpoint["controls"]]
    values = matrix(rows, plan["suites"][name], methods, endpoint["metric"])
    return assess_values(plan, name, values, timing)


def assess_values(plan, name, values, timing=None):
    """Evaluate a paired matrix ordered by target, then named controls."""
    endpoint = plan["primary"][name]
    stats = plan["inference"]
    controls = endpoint["controls"]
    target = endpoint["method"]
    metric = endpoint["metric"]
    require(
        values.ndim == 2 and values.shape[1] == 1 + len(controls),
        "different number of controls",
    )
    x, threshold = contrasts(values, endpoint)
    pairs = sum(len(item["controls"]) for item in plan["primary"].values())
    tail = stats["alpha"] / (2 * pairs)
    seed = [stats["seed"], list(plan["primary"]).index(name)]
    limits, draws = _resample(
        x, tail, stats["replicates"], seed, bounded=metric == "recall"
    )
    means = values.mean(0)
    best = controls[int(np.argmax(means[1:] if metric == "recall" else -means[1:]))]
    lower, upper = limits["envelope"].min(axis=1)
    decision = (
        "passes"
        if lower > threshold
        else "refuted"
        if upper < threshold
        else "unresolved"
    )
    result = {
        "method": target,
        "metric": metric,
        "units": len(x),
        "mean": float(means[0]),
        "best_control": best,
        "threshold": threshold,
        "minimum_contrast": float(x.mean(0).min()),
        "minimum_interval": [float(lower), float(upper)],
        "quality": decision,
        "sensitivity": sensitivity(x, controls, tail, threshold),
        "controls": {
            method: {
                "mean": float(means[j + 1]),
                "contrast": float(x[:, j].mean()),
                **{k: v[:, j].tolist() for k, v in limits.items()},
            }
            for j, method in enumerate(controls)
        },
    }
    result["sensitivity"]["resampling"] = simulation_range(
        draws, limits, tail, pairs, threshold
    )
    if timing is not None:
        result["sensitivity"].update(paired_time(timing, target, best))
        ratio = service(timing, target) / service(timing, best)
        result.update(
            service_ratio=ratio, service_passes=ratio <= stats["max_service_ratio"]
        )
    return result
