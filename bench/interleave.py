"""Exhaustive order sensitivity of two tied passes over Bolt layers 20–24."""

import argparse
import csv
import itertools
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from .archive import checksum, compare
from .assets import digest
from .evidence import require
from .loop_cost import BUDGET, resources, units
from .loop_report import scores
from .loop_tasks import TAIL

CORE = "abcde"
PAIRS = "".join(c * 2 for c in CORE)
CYCLE = CORE * 2
CHECKS = {"stock": "stock", PAIRS: "pair", CYCLE: "cycle"}
FIELDS = ["unit", "path", "global_bytes", "hits", "nll_sum", "losses"]
FITS = ("response.pt", "transform.pt")


def orders(prefix=""):
    """Each occurrence stream must be in ascending layer order."""
    if len(prefix) == 2 * len(CORE):
        yield prefix
        return
    limit = 2
    for c in CORE:
        n = prefix.count(c)
        if n < limit:
            yield from orders(prefix + c)
        limit = n


def neighbors(word):
    """Move a higher layer's first visit ahead of a lower layer's second."""
    for i, (a, b) in enumerate(itertools.pairwise(word)):
        if a < b and a in word[:i] and b not in word[:i]:
            yield a + b, word[:i] + b + a + word[i + 2 :]


def attribution(means):
    """Average the ten loss increments over uniform shortest swap sequences."""
    # Every edge increases the word in lexicographic order.
    words = list(orders())
    forward = dict.fromkeys(words, 0)
    backward = forward.copy()
    forward[PAIRS] = backward[CYCLE] = 1
    for w in words:
        for _, v in neighbors(w):
            forward[v] += forward[w]
    for w in reversed(words):
        for _, v in neighbors(w):
            backward[w] += backward[v]
    count = forward[CYCLE]
    require(count == backward[PAIRS] == 768, "unexpected swap graph")
    weights, effect = {}, {}
    edges = 0
    for w in words:
        for key, v in neighbors(w):
            edges += 1
            n = forward[w] * backward[v]
            weights[key] = weights.get(key, 0) + n
            effect[key] = effect.get(key, 0.0) + (means[v] - means[w]) * n / count
    require(edges == 84 and len(weights) == 10, "incomplete swap graph")
    require(set(weights.values()) == {count}, "different crossing counts")
    require(
        math.isclose(
            math.fsum(effect.values()), means[CYCLE] - means[PAIRS], abs_tol=1e-12
        ),
        "swap contributions do not telescope",
    )
    return {"edges": edges, "sequences": count, "nats_per_token": effect}


def segment_bounds(losses):
    """Lowest mean NLL with at most k contiguous runs of one order per paper.

    The state at (k, order, paper) ends in that order. At the next token,
    continue it or start a run after the best prefix with one fewer run.
    """
    _, _, length = losses.shape
    cost = np.repeat(losses[None, :, :, 0], length, axis=0)
    for t in range(1, length):
        restart = cost[:-1].min(axis=1, keepdims=True)
        np.minimum(cost[1:], restart, out=cost[1:])
        cost += losses[None, :, :, t]
    values = cost.min(axis=1).mean(axis=1) / length
    require(
        np.all(np.diff(values) <= 1e-12)
        and math.isclose(
            values[0], losses.mean(axis=2).min(axis=0).mean(), abs_tol=1e-12
        )
        and math.isclose(values[-1], losses.min(axis=0).mean(), abs_tol=1e-12),
        "inconsistent segmentation bounds",
    )
    return values.tolist()


def observations(directory, base):
    papers = units()
    reference = scores(base / "depth/text.csv", "text", papers)
    names = ["stock", *orders()]
    require(len(set(names)) == len(names) == 43, "incomplete enumeration")
    losses, hits = {}, {}
    with (directory / "orders.csv").open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == FIELDS, "unexpected order columns")
        for r in reader:
            require(None not in r and None not in r.values(), "ragged order row")
            u, w = int(r["unit"]), r["path"]
            key = w, u
            require(
                u in papers
                and str(u) == r["unit"]
                and w in names
                and key not in losses,
                "order key",
            )
            source = reference[u, "guarded_" + CHECKS.get(w, "pair"), "text"]
            require(r["global_bytes"] == str(source["global_bytes"]), "cache changed")
            require(re.fullmatch(f"[01]{{{TAIL}}}", r["hits"]), "invalid hit mask")
            hit = list(map(int, r["hits"]))
            values = list(map(float, r["losses"].split(" ")))
            require(len(values) == TAIL, "invalid loss count")
            for a, b in zip(values, hit, strict=True):
                require(
                    0 <= a <= math.log(262144) + (0 if b else 60) + 1e-5
                    and (b or a >= math.log(2) - 1e-5)
                    and float(np.float32(a)) == a,
                    "loss inconsistent with FP32 softcapped predictions",
                )
            total = float(r["nll_sum"])
            require(
                abs(math.fsum(values) - total) <= 8 * math.ulp(total)
                and math.isfinite(total),
                "loss sum differs from token scores",
            )
            if w in CHECKS:
                require(
                    sum(hit) == source["matched"] and total == source["nll_sum"],
                    "reference replay differs",
                )
            losses[key] = values
            hits[key] = hit
    require(len(losses) == len(papers) * len(names), "incomplete order results")

    def cube(d):
        return np.array([[d[w, u] for u in papers] for w in names])

    return names, cube(losses), cube(hits)


def analyze(directory, base):
    names, loss, hits = observations(directory, base)
    means = dict(zip(names, loss.mean(axis=(1, 2)).tolist(), strict=True))
    stock = means["stock"]
    schedules = {}
    for i, w in enumerate(names):
        schedules[w] = {
            "nll": means[w],
            "perplexity": math.exp(means[w]),
            "matched": int(hits[i].sum()),
            "papers_below_stock": int((loss[i].sum(1) < loss[0].sum(1)).sum()),
        }
    best = min(names[1:], key=means.get)
    bounds = segment_bounds(loss[1:])
    return {
        "tokens": int(loss[0].size),
        "schedules": schedules,
        "best_fixed_loop": best,
        "oracle": {
            "loop_nll_by_run_cap": bounds,
            "papers_improved": int((loss[1:].mean(2).min(0) < loss[0].mean(1)).sum()),
            "first_cap_below_stock": next(
                (k for k, v in enumerate(bounds, 1) if v < stock), None
            ),
            "first_cap_below_margin": next(
                (k for k, v in enumerate(bounds, 1) if v < stock + math.log(0.995)),
                None,
            ),
            "with_stock_paper_nll": float(loss.mean(2).min(0).mean()),
            "with_stock_token_nll": float(loss.min(0).mean()),
        },
        "swaps": attribution(means),
    }


def records(directory, base):
    return {
        "protocol": {
            "scope": "exploratory",
            "papers": units(),
            "orders": list(orders()),
            "layers": list(range(20, 25)),
            "step": 0.5,
            "tokens": TAIL,
            "global_bytes": BUDGET,
            "loop_cost": resources("text", "pair", "guarded"),
        },
        "reference": digest(base / "depth/text.csv"),
        "evidence": {
            file: digest(directory / file) for file in ("orders.csv", "summary.json")
        },
    }


def verify(directory, base, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    revision, fits = manifest.pop("measurement_revision"), manifest.pop("fits")
    require(re.fullmatch("[0-9a-f]{64}", revision), "invalid measurement revision")
    compare(manifest, records(directory, base), "manifest")
    depth = json.loads((base / "depth/manifest.json").read_text())
    require(
        manifest["reference"] == depth["evidence"]["text.csv"], "different reference"
    )
    compare(fits, {k: depth["fits"][k] for k in FITS}, "fits")
    if history:
        root = Path(__file__).resolve().parents[1]
        files = (
            "bench/interleave.py",
            "bench/interleave_eval.py",
            "bench/loop_eval.py",
            "bench/loop_cost.py",
            "bench/loop_tasks.py",
            "bench/loop_report.py",
            "bench/bolt_eval.py",
            "wigra/loop.py",
            "wigra/bolt.py",
        )
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
            cwd=root,
            check=True,
        )
        subprocess.run(
            ["git", "diff", "--quiet", revision, "HEAD", "--", *files],
            cwd=root,
            check=True,
        )
    if data:
        for k in FITS:
            require(checksum(data / k) == fits[k], "different " + k)
    compare(
        analyze(directory, base), json.loads((directory / "summary.json").read_text())
    )
    print("Verified all interleavings, reference replays and hindsight bounds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--base", type=Path, required=True, help="parent of depth/")
    parser.add_argument("--output", type=Path, help="analyze a new table")
    parser.add_argument("--data", type=Path, help="verify fitted arrays")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.output:
        if args.data or args.history:
            parser.error("use --data or --history only to verify a release")
        result = analyze(args.directory, args.base)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        verify(args.directory, args.base, args.data, history=args.history)
