"""Check finite resampling error for the discrete, paper-level recall contrasts."""

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from . import paired_depth, paired_precision
from .evidence import require

# Each of twelve two-sided comparisons receives 1% / 24 per tail.
TAIL = 2400


def statistics(rows, papers):
    """Write each paired effect as radius * integer / 8."""
    vectors = defaultdict(list)
    for u in papers:

        def hits(m, task="file", part=slice(None), *, paper=u):
            return rows[paper, m, task]["answers"][part].count("1")

        live = paired_depth.TARGET
        for m in paired_depth.NAMES:
            if m != live:
                vectors[m].append(hits(live) - hits(m))
        vectors["direct"].append(hits(live, "bin") - hits("guarded_stock", "bin"))
        for c in paired_depth.DESIGN:
            update = hits(c + "_pair", part=slice(4)) - hits(
                c + "_stock", part=slice(4)
            )
            same = hits(c + "_pair", part=slice(4, None)) - hits(
                c + "_stock", part=slice(4, None)
            )
            if c == "guarded":
                vectors["updated"].append(2 * update)
                vectors["unchanged"].append(2 * same)
            vectors[c + "_interaction"].append(update - same)
    return vectors


def quantiles(hist):
    """Invert the exact empirical CDF of the sum of n draws with replacement.

    If f is the histogram polynomial and g=f**n, f g' = n f' g gives
    the next coefficient from at most sixteen previous coefficients.
    """
    require(hist and all(c > 0 for c in hist.values()), "empty histogram bin")
    n = sum(hist.values())
    first = min(hist)
    require(-8 <= first <= max(hist) <= 8 and n > 0, "invalid lattice")
    terms = [(x - first, c) for x, c in hist.items() if x > first]
    total = n**n
    width = max(hist) - first
    previous = deque(maxlen=width)
    coefficient = hist[first] ** n
    cumulative = 0
    bounds = []
    targets = (total, (TAIL - 1) * total)
    for k in range(n * width + 1):
        if k:
            numerator = sum(
                ((n + 1) * j - k) * c * previous[j - 1] for j, c in terms if j <= k
            )
            coefficient, rem = divmod(numerator, k * hist[first])
            require(coefficient >= 0 and rem == 0, "invalid convolution")
        previous.appendleft(coefficient)
        cumulative += coefficient
        while len(bounds) < 2 and TAIL * cumulative >= targets[len(bounds)]:
            bounds.append(k + n * first)
    require(
        cumulative == total and len(bounds) == 2, "incomplete bootstrap distribution"
    )
    return bounds


def evidence(hist, sign, null):
    """Exact mixture divided by the rejection threshold for the signed data."""
    a, b = null.numerator, null.denominator
    den = 128 * (b + a)
    require(den > 0, "null must exceed minus one")
    terms = [(sign * z * b - 8 * a, c) for z, c in hist.items()]
    value = sum(
        math.prod((den + j * d) ** count for d, count in terms) for j in range(1, 17)
    )
    return Fraction(value, 16 * TAIL * den ** sum(hist.values()))


def audit(rows, papers, summary):
    z = statistics(rows, papers)
    require(len(z) == 12 and z.keys() == summary["effects"].keys(), "different family")
    boot = {}
    changes = []
    ratios = {}
    n = len(papers)
    for name, x in z.items():
        r = 2 if name.endswith("_interaction") else 1
        h = Counter(x)
        saved = summary["effects"][name]
        require(r * sum(x) / (8 * n) == saved["mean"], "different paired mean")
        boot[name] = [r * q / (8 * n) for q in quantiles(h)]
        for i, sign in enumerate((1, -1)):
            # Check the saved inverse by exact inequalities on either side.
            value = sign * Fraction(saved["betting"][i]) / r
            tol = Fraction(1, 10**12) / r
            require(
                evidence(h, sign, value - tol) >= 1
                and evidence(h, sign, value + tol) < 1,
                "different mixture endpoint",
            )
        outer = [
            bound(saved["betting"][i], saved["t"][i], boot[name][i])
            for i, bound in enumerate((min, max))
        ]
        if outer != saved["envelope"]:
            changes.append(name)
        if name in ("updated", "unchanged", "guarded_interaction"):
            ratios[name] = float(
                evidence(h, -1 if name == "unchanged" else 1, Fraction(0))
            )
    return {
        "exact_percentile_limits": boot,
        "changed_envelopes": changes,
        "split_evidence_over_threshold": ratios,
    }


def analyze(directory, precision=False):
    papers = paired_depth.units()
    base = directory / "paired"
    summaries = {"original": json.loads((base / "summary.json").read_text())}
    if precision:
        folder = directory / "precision"
        _, scored = paired_precision.read(folder, base, papers)
        summaries.update(json.loads((folder / "summary.json").read_text())["cells"])
    else:
        scored = {"original": paired_depth.read(base / "pairs.csv", papers)}
    return {name: audit(rows, papers, summaries[name]) for name, rows in scored.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--precision", action="store_true", help="include the four numerical checks"
    )
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.precision), sort_keys=True, indent=2))
