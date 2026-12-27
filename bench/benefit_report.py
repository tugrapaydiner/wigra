"""Reconstruct the fitted selectors and verify the independent depth replication."""

import argparse
import csv
import json
import math
import re
import subprocess
from itertools import product
from pathlib import Path

import numpy as np

from .archive import checksum, compare
from .assets import ASSETS, digest
from .benefit import (
    FIT,
    HELD_OUT,
    POLICIES,
    TASKS,
    cost,
    decisions,
    fit,
    orders,
    predict,
    protocol,
    read_features,
    responses,
)
from .evidence import require
from .inference import assess_values, median_band
from .loop_cost import BRANCHES, QUERY, state_bytes
from .loop_report import check_responses, check_storage, number
from .route_cost import ROUTERS, papers, permutation
from .route_report import FITS, SCORES, TIMES

FILES = ("fit.csv", "probes.csv", "outcomes.csv", "timing.csv")


def read(path, timing=False):
    """Check standalone costs, including the variable number of long branches."""
    fields = list(TIMES if timing else SCORES) + ["policy_bytes"]
    if timing:
        fields[0] = "unit"
    with path.open(newline="") as f:
        table = csv.DictReader(f, strict=True)
        require(table.fieldnames == fields, "unexpected score columns")
        for row in table:
            require(None not in row and None not in row.values(), "ragged row")
            for k, v in row.items():
                if k in (
                    "task",
                    "method",
                    "answers",
                    "obsolete",
                    "different",
                    "extended",
                ):
                    continue
                if k == "nll_sum":
                    require(re.fullmatch("[0-9eE+.-]+", v), "invalid loss")
                    row[k] = float(v)
                else:
                    row[k] = number(v)
            size = row["global_bytes"]
            check_storage("guarded", size)
            require(
                row["state_bytes"] == state_bytes(size, BRANCHES, QUERY), "cache size"
            )
            extra = (row["calls"] - 560) // 5
            require(
                all(row[k] == v for k, v in cost(row["method"], extra).items()),
                "inconsistent resources",
            )
            yield row


def restore(mask, group):
    inv = np.stack([permutation(i).argsort() for i in group])
    return np.take_along_axis(mask.reshape(len(group), 16), inv, axis=1).reshape(
        -1, 2, 8
    )


def calibrate(path, base):
    x = read_features(path, FIT)
    y = responses(base)
    weights = fit(x, y)
    # Check that the probes recover all original routing decisions on the 81 papers.
    order = {i: k for k, i in enumerate(FIT)}
    masks = {m: restore(decisions(m, x, weights), FIT) for m in ROUTERS}
    expected = set(product(papers(), ROUTERS, TASKS))
    with (base / "routing" / "routing.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] not in ROUTERS:
                continue
            u, m, t = key = int(r["unit"]), r["method"], r["task"]
            require(key in expected, "unexpected prior observation")
            expected.remove(key)
            require(
                bits(masks[m][order[u], TASKS.index(t)]) == r["extended"],
                "different calibration mask",
            )
    require(not expected, "missing prior routing observation")
    return weights, y.mean(axis=(0, 2))


def bits(a):
    return "".join(str(int(v)) for v in a)


def outcomes(directory, weights):
    x = read_features(directory / "probes.csv", HELD_OUT)
    masks = {m: restore(decisions(m, x, weights), HELD_OUT) for m in POLICIES}
    index = {u: i for i, u in enumerate(HELD_OUT)}
    remaining = set(product(HELD_OUT, POLICIES, TASKS))
    sizes = {}
    rows = {}
    for r in read(directory / "outcomes.csv"):
        u, m, t = key = r["unit"], r["method"], r["task"]
        require(key in remaining, "duplicate or unexpected response")
        remaining.remove(key)
        check_responses(r, True)
        group = masks[m][index[u]]
        require(re.fullmatch("[01]{8}", r["different"]), "discrepancy mask")
        require(
            r["extended"] == bits(group[TASKS.index(t)]), "different policy decision"
        )
        require(r["calls"] == 560 + 5 * int(group.sum()), "batch call count")
        require(
            sizes.setdefault(u, r["global_bytes"]) == r["global_bytes"],
            "prefix changed",
        )
        rows[key] = r
    require(not remaining, "missing responses")
    for (u, m, t), r in rows.items():
        for j, take in enumerate(r["extended"]):
            if r["different"][j] == "0":
                ref = rows[u, "cycle" if take == "1" else "stock", t]
                require(
                    all(r[k][j] == ref[k][j] for k in ("answers", "obsolete")),
                    "counterfactual mismatch",
                )
            else:
                require(
                    m not in ("stock", "cycle") and r["calls"] > 560,
                    "different fixed path",
                )
    return rows, masks, restore(predict(x, weights), HELD_OUT)


def diagnostic(rows, masks, scores, base, j):
    """Diagnose value estimation and selection on fixed-path outcomes only."""
    label = TASKS[j]
    short, long = [
        np.array([list(map(int, rows[u, m, label]["answers"])) for u in HELD_OUT])
        for m in ("stock", "cycle")
    ]
    gain = long - short
    active = masks["gain"][:, j]
    n = active.sum(1)
    hits = (gain > 0).sum(1)
    ideal = short.sum() + np.minimum(hits, 4).sum()
    fitted = scores[:, j]
    actual = short.sum() + gain[active].sum()
    # Deterministic regret bound. The fixed-path oracle can decline unused slots.
    error = np.linalg.norm(gain - fitted, axis=1)
    regret = np.minimum(hits, 4) - (gain * active).sum(1)
    require(np.all(regret <= math.sqrt(8) * error + 1e-10), "invalid regret")
    return {
        "only_short": int((gain < 0).sum()),
        "only_long": int(hits.sum()),
        "hindsight": int(ideal),
        "same_count_hindsight": int(
            short.sum() + (np.sort(gain)[:, ::-1] * (np.arange(8) < n[:, None])).sum()
        ),
        "same_count_uniform": float(short.sum() + n @ gain.mean(1)),
        "projected_hits": int(actual),
        "rescued": int((gain[active] > 0).sum()),
        "broken": int((gain[active] < 0).sum()),
        "predicted_gain": float(fitted[active].sum()),
        "estimated_mse": float(np.mean((gain - fitted) ** 2)),
        "constant_mse": float(np.mean((gain - base[j]) ** 2)),
        "count_histogram": np.bincount(n, minlength=5).tolist(),
    }


def quality(directory, base):
    plan = protocol()
    weights, constant = calibrate(directory / "fit.csv", base)
    rows, masks, scores = outcomes(directory, weights)

    def one(m, t):
        sample = [rows[i, m, t] for i in HELD_OUT]
        # A one-row GEMM can round differently from the same path on 16 rows.
        changes = []
        for r in sample:
            for j, take in enumerate(r["extended"]):
                branch = "cycle" if take == "1" else "stock"
                fixed = rows[r["unit"], branch, t]["answers"][j]
                changes.append(int(r["answers"][j]) - int(fixed))
        return {
            "gained_after_regrouping": changes.count(1),
            "lost_after_regrouping": changes.count(-1),
            "correct": sum(r["matched"] for r in sample),
            "latest": sum(r["answers"][:4].count("1") for r in sample),
            "stale": sum(r["obsolete"].count("1") for r in sample),
            "different": sum(r["different"].count("1") for r in sample),
            "extended": sum(r["extended"].count("1") for r in sample),
            "nll": math.fsum(r["nll_sum"] for r in sample) / (8 * len(sample)),
        }

    result = {
        "weights": weights.tolist(),
        "training_means": constant.tolist(),
        "questions_per_task": 8 * len(HELD_OUT),
        "max_state_bytes": max(r["state_bytes"] for r in rows.values()),
        "methods": {m: {t: one(m, t) for t in TASKS} for m in POLICIES},
        "selection": {
            t: diagnostic(rows, masks, scores, constant, j) for j, t in enumerate(TASKS)
        },
        "primary": {},
    }
    for key, rule in plan["primary"].items():
        order = [rule["method"], *rule["controls"]]
        z = np.array(
            [[rows[u, m, rule["task"]]["matched"] / 8 for m in order] for u in HELD_OUT]
        )
        result["primary"][key] = assess_values(plan, key, z)
    return result


def timing(path):
    remaining = {(i, m): j for i, order in orders() if i for j, m in enumerate(order)}
    rows = {}
    sizes = {}
    for r in read(path, True):
        key = r["unit"], r["method"]
        u = r["unit"]
        require(remaining.pop(key, None) == r["order"], "unmatched trial")
        require(r["ns"] > 0 and r["threads"] == 4, "invalid timing")
        require(
            sizes.setdefault(u, r["state_bytes"]) == r["state_bytes"], "different cache"
        )
        rows[key] = r
    require(not remaining, "missing times")
    require(
        all(rows[t, "gain"]["calls"] == rows[t, "count"]["calls"] for t in sizes),
        "quota mismatch",
    )

    def data(m):
        return np.array([rows[u, m]["ns"] for u in sorted(sizes)])

    def summarize(m):
        v = data(m)
        ratios = data("gain") / v
        return {
            "ns": int(np.median(v)),
            "ratio": float(np.median(ratios)),
            "interval_95": median_band(ratios, 0.025).tolist(),
            "calls": sum(rows[u, m]["calls"] for u in sizes),
        }

    return {m: summarize(m) for m in POLICIES}


def analyze(directory, base):
    return {**quality(directory, base), "timing": timing(directory / "timing.csv")}


def records(directory, base):
    return {
        "protocol": protocol(),
        "inputs": {
            k: {"repository": ASSETS[k][0], "revision": ASSETS[k][1]}
            for k in ("bolt", "papers", "wiki")
        },
        "fits": {
            k: json.loads((base / "manifest.json").read_text())["fits"][k] for k in FITS
        },
        "reference": {
            k: digest(base / k) for k in ("depth/ledger.csv", "routing/routing.csv")
        },
        "evidence": {k: digest(directory / k) for k in (*FILES, "summary.json")},
    }


def verify(directory, base, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    revision = manifest.pop("measurement_revision")
    compare(manifest, records(directory, base), "manifest")
    require(re.fullmatch("[a-f0-9]{64}", revision), "invalid revision")
    if history:
        root = Path(__file__).resolve().parents[1]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
            cwd=root,
            check=True,
        )
        files = [
            "wigra",
            "cpp",
            *(
                "bench/" + s + ".py"
                for s in (
                    "benefit",
                    "benefit_report",
                    "benefit_eval",
                    "loop_tasks",
                    "loop_cost",
                    "loop_eval",
                    "route_cost",
                    "route_eval",
                    "inference",
                )
            ),
        ]
        subprocess.run(
            ["git", "diff", "--quiet", revision, "HEAD", "--", *files],
            cwd=root,
            check=True,
        )
    if data:
        from .benefit_eval import audit

        audit(data)
        for name in FITS:
            require(
                checksum(data / name) == manifest["fits"][name], "different " + name
            )
    compare(
        json.loads(json.dumps(analyze(directory, base), allow_nan=False)),
        json.loads((directory / "summary.json").read_text()),
    )
    print(
        "Verified fitted routing, held-out budgets, paired timing and all 15 comparisons."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--history", action="store_true")
    args = p.parse_args()
    if args.output:
        result = analyze(args.directory, args.base or Path("results"))
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        verify(
            args.directory,
            args.base or args.directory.parent,
            args.data,
            history=args.history,
        )
