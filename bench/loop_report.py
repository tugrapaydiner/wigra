"""Check paired depth measurements and evaluate the frozen depth contrasts."""

import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from .archive import checksum, compare
from .assets import ASSETS, digest
from .evidence import require
from .inference import assess_values, median_band
from .loop_cost import (
    BRANCHES,
    BUDGET,
    CODECS,
    DIRECTIONS,
    QUERY,
    TIMING,
    methods,
    orders,
    paths,
    protocol,
    resources,
    state_bytes,
)
from .loop_effects import EFFECTS, INFERENCE, METRICS, ceilings, interventions
from .loop_tasks import TAIL, audit

SCORES = [
    "unit",
    "codec",
    "path",
    "task",
    "tokens",
    "matched",
    "answers",
    "obsolete",
    "nll_sum",
    "ranks",
    "bitplanes",
    "moved",
    "flips",
    "global_bytes",
    "state_bytes",
    "layers",
    "distinct",
    "gate_bytes",
    "encode_products",
    "decode_products",
    "mix_coordinates",
]
LATENCY = [
    "trial",
    "order",
    "stage",
    "codec",
    "path",
    "ns",
    "threads",
    "global_bytes",
    "state_bytes",
    "static_bytes",
    "weight_bytes",
]
NAMES = {"codec", "path", "task", "answers", "obsolete", "stage"}
FIXED = {"dense": 6291456, "kivi32": 1179648, "kivi64": 983040}
# Unique text parameter storage and static codec tensor tables, in bytes.
MODEL_BYTES = 9_257_138_688  # Excludes 35 BF16 layer_scalar buffers.
TABLE_BYTES = 12_600_328
FITS = ("anchor.npz", "response.pt", "transform.pt")


def number(s):
    require(re.fullmatch(r"0|[1-9][0-9]*", s), "expected an unsigned integer")
    return int(s)


def table(path, fields):
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == fields, "different evidence columns")
        for row in reader:
            require(None not in row and None not in row.values(), "ragged row")
            for k, v in row.items():
                if k in NAMES:
                    continue
                if k in ("ranks", "bitplanes"):
                    row[k] = tuple(map(number, v.split(" "))) if v else ()
                elif k == "nll_sum":
                    require(re.fullmatch(r"[0-9.eE+-]+", v), "invalid loss")
                    row[k] = float(v)
                else:
                    row[k] = number(v)
            yield row


def check_storage(codec, size):
    if codec in DIRECTIONS:
        # 9,288 bit planes and fixed-size tags, means and exact rows.
        require(1222656 <= size <= BUDGET and size % 2 == 0, "payload size")
    else:
        require(size == FIXED[codec], "baseline payload size")


def allocation(r):
    codec = r["codec"]
    size = r["global_bytes"]
    rank, planes = r["ranks"], r["bitplanes"]
    check_storage(codec, size)
    if codec in DIRECTIONS:
        require(len(rank) == len(planes) == 6 and sum(planes) == 9288, "bit budget")
        for j, (a, b) in enumerate(zip(rank, planes, strict=True)):
            require(0 < a <= 512 and a <= b <= 6 * a, "rank and precision")
            require(b >= 1393 + (j == 0), "protected allocation")
        require(size == 1222656 + 2 * sum(rank), "rank-dependent storage")
    else:
        require(not planes and not rank, "unexpected direction counts")
    if codec not in ("guardrate", "visits"):
        require(r["moved"] == r["flips"] == 0, "unexpected allocation change")
    return rank, planes, r["moved"], r["flips"], size


def check_changes(current, baseline):
    rank, planes, moved, flips, _ = current
    a, b = baseline[:2]

    def gap(x, y):
        return sum(abs(i - j) for i, j in zip(x, y, strict=True))

    require(gap(planes, b) <= 2 * moved <= 2 * sum(planes), "bit movement")
    require(gap(rank, a) <= flips <= 2 * moved, "rank changes")
    require((sum(rank) - sum(a) + flips) % 2 == 0, "inconsistent rank changes")
    require(
        flips <= sum(min(i + j, 1024 - i - j) for i, j in zip(rank, a, strict=True)),
        "impossible support change",
    )


def check_responses(r, ledger):
    hits, n = r["matched"], r["tokens"]
    require(n == (8 if ledger else TAIL) and hits <= n, "different trial size")
    answer, old = r["answers"], r["obsolete"]
    if ledger:
        require(
            re.fullmatch("[01]{8}", answer)
            and re.fullmatch("[01]{4}0000", old)
            and answer.count("1") == hits
            and not int(answer, 2) & int(old, 2),
            "invalid response masks",
        )
    else:
        require(not answer and not old, "unexpected response masks")
    high = 60 + math.log(26 if ledger else 262144)
    require(
        (n - hits) * math.log(2) - 1e-5 <= r["nll_sum"] <= n * high
        and r["nll_sum"] >= 0,
        "loss inconsistent with predictions",
    )


def scores(path, task, papers):
    ledger = task == "ledger"
    labels = ("bin", "file") if ledger else ("text",)
    batch, steps = (BRANCHES, QUERY) if ledger else (1, TAIL)
    costs = {f"{c}_{p}": resources(task, p, c) for c, p in methods(task)}
    expected = {(u, name, label) for u in papers for name in costs for label in labels}
    rows, states = {}, {}
    for r in table(path, SCORES):
        u, c = r["unit"], r["codec"]
        name = c + "_" + r["path"]
        key = u, name, r["task"]
        require(key in expected, "duplicate or unexpected measurement")
        expected.remove(key)
        check_responses(r, ledger)
        require(
            all(r[k] == v for k, v in costs[name].items())
            and state_bytes(r["global_bytes"], batch, steps) == r["state_bytes"],
            "different decoder cost",
        )
        state = allocation(r)
        require(states.setdefault((u, c), state) == state, "changed shared state")
        rows[key] = r
    require(not expected, "incomplete paired observations")
    for u in papers:
        for c in ("guardrate", "visits"):
            check_changes(states[u, c], states[u, "guarded"])
    return rows


def outcomes(rows, papers, method, label):
    group = [rows[u, method, label] for u in papers]
    tokens = sum(r["tokens"] for r in group)
    nll = math.fsum(r["nll_sum"] for r in group) / tokens
    result = {
        "tokens": tokens,
        "matched": sum(r["matched"] for r in group),
        "nll": nll,
    }
    if label == "text":
        result["perplexity"] = math.exp(nll)
    else:
        result.update(
            corrected=sum(r["answers"][:4].count("1") for r in group),
            stale=sum(r["obsolete"].count("1") for r in group),
        )
    if label == "file":
        # Labels have identical index order in the two lookup conditions.
        result["both"] = sum(
            (
                int(r["answers"], 2) & int(rows[u, method, "bin"]["answers"], 2)
            ).bit_count()
            for u, r in zip(papers, group, strict=True)
        )
    return result


def usage(rows, papers, codec, label):
    method = codec + "_" + paths(codec)[0]
    group = [rows[u, method, label] for u in papers]
    result = {
        "max_global_bytes": max(r["global_bytes"] for r in group),
        "max_state_bytes": max(r["state_bytes"] for r in group),
    }
    if codec in DIRECTIONS:
        result.update(
            ranks=np.mean([r["ranks"] for r in group], axis=0).tolist(),
            bitplanes=np.mean([r["bitplanes"] for r in group], axis=0).tolist(),
            moved=sum(r["moved"] for r in group),
            flips=sum(r["flips"] for r in group),
            moved_papers=sum(r["moved"] > 0 for r in group),
            changed_support_papers=sum(r["flips"] > 0 for r in group),
        )
    return result


def replication(path, rows, papers):
    """Paired implementation checks. The FP64 reference has no compute cap."""
    alternatives = [f"{c}_{p}" for c in ("guarded", "visits") for p in paths(c)]
    expected = {
        (u, m, t) for u in papers for m in alternatives for t in ("bin", "file", "text")
    }
    alternate, states = {}, {}
    for r in table(path, SCORES[:11] + ["global_bytes"]):
        u, c, label = r["unit"], r["codec"], r["task"]
        key = u, c + "_" + r["path"], label
        require(key in expected, "duplicate or unexpected replica")
        expected.remove(key)
        check_responses(r, label != "text")
        state = allocation({**r, "moved": 0, "flips": 0})
        require(
            states.setdefault((u, c, label == "text"), state) == state,
            "different replica cache",
        )
        alternate[key] = r
    require(not expected, "incomplete replica")
    result = {}
    for task in ("bin", "file", "text"):
        result[task] = {}
        for name in alternatives:
            keys = [(u, name, task) for u in papers]
            pairs = [(rows[k], alternate[k]) for k in keys]
            result[task][name] = {
                "main": outcomes(rows, papers, name, task),
                "replica": outcomes(alternate, papers, name, task),
                "same_counts": sum(
                    a["ranks"] == b["ranks"] and a["bitplanes"] == b["bitplanes"]
                    for a, b in pairs
                ),
                "mean_absolute_nll_difference": math.fsum(
                    abs(a["nll_sum"] - b["nll_sum"]) / a["tokens"] for a, b in pairs
                )
                / len(keys),
            }
            if task != "text":
                result[task][name]["changed_hits"] = sum(
                    (int(a["answers"], 2) ^ int(b["answers"], 2)).bit_count()
                    for a, b in pairs
                )
    return result


def quality(directory):
    plan = protocol()
    papers = plan["papers"]
    result = {"primary": {}, "usage": {}, "outcomes": {}}
    rows = {}
    for task, labels in (("ledger", ("bin", "file")), ("text", ("text",))):
        rows.update(scores(directory / (task + ".csv"), task, papers))
        result["usage"][task] = {
            c: usage(rows, papers, c, labels[0]) for c in CODECS[task]
        }
        for label in labels:
            result["outcomes"][label] = {
                f"{c}_{p}": outcomes(rows, papers, f"{c}_{p}", label)
                for c, p in methods(task)
            }

    result["effects"] = interventions(rows, papers)
    result["ceilings"] = ceilings(rows, papers)
    result["replication"] = replication(
        directory / "replica.csv", rows, plan["replica_papers"]
    )

    def per_token(row, field):
        return row[field] / row["tokens"]

    for name, endpoint in plan["primary"].items():
        order = [endpoint["method"], *endpoint["controls"]]
        field = "matched" if endpoint["metric"] == "recall" else "nll_sum"
        values = np.array(
            [
                [per_token(rows[u, m, endpoint["task"]], field) for m in order]
                for u in papers
            ]
        )
        result["primary"][name] = assess_values(plan, name, values)
        if endpoint["metric"] == "nll":
            kept = values[~np.isin(papers, plan["target_overlap_papers"])]
            means = kept.mean(0)
            best = int(np.argmin(means[1:])) + 1
            result["primary"][name]["sensitivity"]["without_shared_targets"] = {
                "papers": len(kept),
                "mean": float(means[0]),
                "best_control": order[best],
                "minimum_contrast": float(means[best] - means[0]),
            }
    return result


def latency(path):
    expected = {
        (trial, index): job
        for trial, jobs in orders()
        if trial
        for index, job in enumerate(jobs)
    }
    samples = {}
    memory = {}
    model = set()
    for r in table(path, LATENCY):
        trial, stage, c, p = (r[k] for k in ("trial", "stage", "codec", "path"))
        key = trial, r["order"]
        require(expected.pop(key, None) == (stage, c, p), "different timing order")
        check_storage(c, r["global_bytes"])
        require(
            r["state_bytes"] == state_bytes(r["global_bytes"], BRANCHES, QUERY),
            "different timing state",
        )
        require(r["threads"] == TIMING["threads"] and r["ns"] > 0, "invalid timing")
        state = (r["global_bytes"], r["state_bytes"])
        require(memory.setdefault(c, state) == state, "different repeated state")
        model.add(r["weight_bytes"])
        gate = 6144 if p in ("anchor", "anchor_pair") else 0
        require(
            r["static_bytes"] == gate + (TABLE_BYTES if c in DIRECTIONS else 0),
            "calibration storage",
        )
        samples[trial, stage, c, p] = r["ns"]
    require(
        not expected and model == {MODEL_BYTES}, "incomplete or different measurements"
    )

    def read(stage, c, p=""):
        return np.array(
            [samples[i, stage, c, p] for i in range(1, TIMING["rounds"] + 1)]
        )

    def ratio(a, b):
        x = a / b
        return {
            "median": float(np.median(x)),
            "interval_95": median_band(x, 0.025).tolist(),
        }

    common = read("prefill", "dense")
    result = {
        "weight_bytes": MODEL_BYTES,
        "table_bytes": TABLE_BYTES,
        "prefill_ns": int(np.median(common)),
        "known_full_ns": int(np.median(read("full", "guarded", "stock"))),
        "prime_to_full": ratio(
            read("prime", "guarded"), read("full", "guarded", "stock")
        ),
        "methods": {},
    }
    for c in CODECS["ledger"]:
        encode = read("encode", c) if c != "dense" else np.zeros_like(common)
        prime = read("prime", c)
        stock = read("answer", "guarded" if c == "visits" else c, "stock")
        for p in paths(c):
            answer = read("answer", c, p)
            result["methods"][c + "_" + p] = {
                "encode_ns": int(np.median(encode)),
                "prime_ns": int(np.median(prime)),
                "answer_ns": int(np.median(answer)),
                "sum_ns": int(np.median(common + encode + prime + answer)),
                "answer_to_stock": ratio(answer, stock),
            }
    return result


def analyze(directory):
    result = quality(directory)
    result["timing"] = latency(directory / "timing.csv")
    return result


def records(directory):
    return {
        "protocol": protocol(),
        "interventions": {
            "contrasts": {k: list(v) for k, v in EFFECTS.items()},
            "metrics": list(METRICS),
            "inference": INFERENCE,
        },
        "inputs": {
            key: {"repository": ASSETS[key][0], "revision": ASSETS[key][1]}
            for key in ("bolt", "wiki", "papers")
        },
        "evidence": {
            file: digest(directory / file)
            for file in (
                "ledger.csv",
                "text.csv",
                "replica.csv",
                "timing.csv",
                "summary.json",
            )
        },
    }


def verify(directory, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    revision = manifest.pop("measurement_revision")
    analysis = manifest.pop("analysis_revision")
    overlap = manifest.pop("overlap")
    require(
        overlap["papers"] == len(protocol()["papers"])
        and overlap["shared_paper_ids"] == overlap["wiki_train_overlap"] == 0
        and overlap["target_overlap_papers"] == protocol()["target_overlap_papers"],
        "different passage overlap",
    )
    fits = manifest.pop("fits")
    require(set(fits) == set(FITS), "different calibration inventory")
    for value in (revision, analysis, *fits.values()):
        require(re.fullmatch("[0-9a-f]{64}", value), "invalid source or fit digest")
    compare(manifest, records(directory), "manifest")
    if history:
        root = Path(__file__).resolve().parents[1]

        def trace(start, end, files):
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", start, end],
                cwd=root,
                check=True,
            )
            subprocess.run(
                ["git", "diff", "--exit-code", "--quiet", start, "HEAD", "--", *files],
                cwd=root,
                check=True,
            )

        trace(
            revision,
            analysis,
            (
                "bench/loop_eval.py",
                "bench/loop_replica.py",
                "bench/loop_tasks.py",
                "bench/loop_cost.py",
                "bench/loop_timing.py",
                "bench/anchor.py",
                "bench/bolt_eval.py",
                "bench/bolt_replica.py",
                "wigra/loop.py",
                "wigra/bolt.py",
            ),
        )
        trace(
            analysis,
            "HEAD",
            ("bench/loop_report.py", "bench/loop_effects.py", "bench/inference.py"),
        )
    if data:
        compare(audit(data), overlap, "overlap")
        for name in FITS:
            require(checksum(data / name) == fits[name], "different " + name)
    saved = json.loads((directory / "summary.json").read_text())
    result = json.loads(json.dumps(analyze(directory), allow_nan=False))
    compare(result, saved)
    print("Verified the depth experiment and recomputed all paired comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--output", type=Path, help="analyze new CSVs instead of checking a release"
    )
    parser.add_argument("--data", type=Path, help="verify fitted arrays")
    parser.add_argument(
        "--history", action="store_true", help="verify measurement code in a full clone"
    )
    args = parser.parse_args()
    if args.output:
        if args.data or args.history:
            parser.error("use --data or --history only to check an existing release")
        summary = analyze(args.directory)
        with args.output.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
    else:
        verify(args.directory, args.data, history=args.history)
