"""Hindsight bounds for routing four of eight lookups through paired layers."""

import argparse
import json
from itertools import accumulate
from pathlib import Path

from .paired_depth import DESIGN, NAMES, TARGET, read, units


def bounds(rows, papers, codec):
    """Minimum and maximum hits at each distance from pairing all updates."""
    bins = [0] * 5
    reference = 0
    updated = unchanged = 0
    for paper in papers:
        stock = rows[paper, codec + "_stock", "file"]["answers"]
        pair = rows[paper, codec + "_pair", "file"]["answers"]
        change = [int(b) - int(a) for a, b in zip(stock, pair, strict=True)]
        reference += pair[:4].count("1") + stock[4:].count("1")
        updated += sum(change[:4])
        unchanged += sum(change[4:])
        # To minimize hits, remove the most useful paired visits first
        # and assign their slots to the least useful remaining visits.
        remove = sorted(change[:4], reverse=True)
        add = sorted(change[4:])
        for lost, gained in zip(remove, add, strict=True):
            bins[2 + gained - lost] += 1

    def sweep(order):
        steps = (d for d in order for _ in range(bins[2 + d]))
        return list(accumulate(steps, initial=reference))

    return (
        sweep(range(-2, 3)),
        sweep(range(2, -3, -1)),
        {
            "paired_minus_stock_on_updates": updated,
            "paired_minus_stock_on_unchanged": unchanged,
            "pair_updates_only": reference,
            "swap_effect_counts": dict(zip(range(-2, 3), bins, strict=True)),
        },
    )


def analyze(directory, swaps):
    papers = units()
    rows = read(directory / "pairs.csv", papers)
    return selection(rows, papers, swaps)


def selection(rows, papers, swaps):
    """Compare the hit bounds with the strongest recorded alternative."""
    if not 0 <= swaps <= 4 * len(papers):
        raise ValueError(f"total swaps must be between 0 and {4 * len(papers)}")
    leading = max(
        sum(rows[u, name, "file"]["matched"] for u in papers)
        for name in NAMES
        if name != TARGET
    )
    # Strictly more than one percentage point, without statistical inference.
    required = leading + (8 * len(papers)) // 100 + 1
    result = {}
    for codec in DESIGN:
        low, high, summary = bounds(rows, papers, codec)
        result[codec] = {
            **summary,
            "minimum_hits": low[swaps],
            "maximum_hits": high[swaps],
            "first_count_that_can_clear_margin": next(
                (q for q, hits in enumerate(high) if hits >= required), None
            ),
            "first_count_that_can_miss_margin": next(
                (q for q, hits in enumerate(low) if hits < required), None
            ),
        }
    return {
        "two_hop_questions": 8 * len(papers),
        "leading_control_hits": leading,
        "required_hits": required,
        "swaps": swaps,
        "bounds": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--swaps", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.swaps), indent=2))
