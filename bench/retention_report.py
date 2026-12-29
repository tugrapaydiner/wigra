"""Recompute the C4 decisions, resource checks and read diagnostics from CSV."""

import csv
import math
from collections import Counter
from statistics import fmean

from bench.retention_cost import ALLOC, WIDTHS, WORDS, check
from bench.retention_design import PLANS, REFERENCE, REPLICATE
from bench.retention_diagnostics import CUTS, FORECASTS, cuts, forecasts, replication
from bench.retention_order import describe
from bench.retention_rows import collect, read, require
from bench.retention_stats import COUNTS, ENDPOINTS, analyze

DETAILS = {
    "cuts": (CUTS, (), CUTS[7:]),
    "allocation": (ALLOC, WORDS, ALLOC[-3:]),
    "forecasts": (FORECASTS, ("key", "value"), FORECASTS[5:10]),
}
CHARGES = ("state", "common", "products", "reconstruct", "transitions", "comparisons")


def details(path, table):
    fields, words, floats = DETAILS[table]
    with path.open(newline="") as stream:
        rows = csv.reader(stream, strict=True)
        require(tuple(next(rows, ())) == fields, "unexpected diagnostic columns")
        seen = False
        for values in rows:
            row = dict(zip(fields, values, strict=True))
            for key, value in row.items():
                if key in floats:
                    number = float(value)
                    require(math.isfinite(number) and number >= 0, "invalid loss")
                    row[key] = number
                elif key not in words:
                    require(
                        value.isascii()
                        and value.isdecimal()
                        and str(int(value)) == value,
                        "invalid count",
                    )
                    row[key] = int(value)
            yield row
            seen = True
        require(seen, "empty diagnostic file")


def resources(records):
    """All counts are per document except recurrent arithmetic (layer and token)."""
    result = {}
    for name, tasks in records.items():
        result[name] = {}
        for task, group in tasks.items():
            high = {k: max(r[k] for r in group) for k in CHARGES}
            result[name][task] = {
                "maximum": high,
                "mean_state": fmean(r["state"] for r in group),
                "max_retained": max(r["state"] + r["common"] for r in group),
                "max_payload_fraction": high["state"]
                / (
                    (73728 * 24)
                    if group[0]["model"] == "rwkv"
                    else 1200 * (1024 if task == "text" else 2048)
                ),
            }
    return result


def descriptive(records):
    """Descriptive outcomes have no influence on the joint test."""
    result = {}
    for name, tasks in records.items():
        result[name] = {}
        for task, rows in tasks.items():
            tokens = sum(row["tokens"] for row in rows)
            totals = {
                "tokens": tokens,
                "nll": fmean(r["nll"] for r in rows),
                "kl": fmean(r["kl"] for r in rows),
                "kl_tail": fmean(r["kl_tail"] for r in rows),
                "correct": sum(r["correct"] for r in rows),
                "agreement": sum(r["agree"] for r in rows) / tokens,
            }
            if task == "records":
                totals.update(
                    {
                        k: sum(r[k] for r in rows)
                        for k in ("changed", "unchanged", "stale", "restricted")
                    }
                )
            result[name][task] = totals
    return result


def geometry(records, fields):
    """Summarize the six width histograms and gain adjustments by method."""
    ids = {r["unit"]: task for task, rows in records["dense"].items() for r in rows}
    result = {}
    groups = {}
    for row in fields:
        task = ids[row["unit"]]
        groups.setdefault((row["method"], task), []).append(row)
    for (name, task), rows in sorted(groups.items()):
        n = len(records[name][task])
        require(len(rows) == n * 6, "incomplete field observations")
        by_field = {}
        for role in ("key", "value"):
            selection = [r for r in rows if r["part"] == role]
            by_field[role] = {
                "mean_rank": fmean(r["rank"] for r in selection),
                "mean_planes": fmean(r["planes"] for r in selection),
                "mean_gain_deviation": fmean(r["gain_deviation"] for r in selection),
                "width_counts": [sum(r[k] for r in selection) for k in WIDTHS],
            }
        result.setdefault(name, {})[task] = by_field
    return result


def diagnostics(folder, model, main, replica):
    if model == "rwkv":
        check(main)
        check(replica, replica=True)
        return {"cuts": cuts(main, details(folder / "cuts.csv", "cuts"))}
    fields = list(details(folder / "allocation.csv", "allocation"))
    other = list(details(folder / "replica_allocation.csv", "allocation"))
    check(main, fields)
    check(replica, other, replica=True)
    task_of = {r["unit"]: t for t, a in main["dense"].items() for r in a}
    require(len(task_of) == sum(COUNTS.values()), "overlapping tasks")
    library = list(details(folder / "forecasts.csv", "forecasts"))
    require(all(r["unit"] in task_of for r in library), "unknown forecast")
    return {
        "directions": geometry(main, fields),
        "replica_directions": geometry(replica, other),
        "forecasts": {
            task: forecasts(
                main,
                task,
                [r for r in library if task_of[r["unit"]] == task],
                [r for r in fields if task_of[r["unit"]] == task],
            )
            for task in COUNTS
        },
    }


def decision(outcomes, repeat, service):
    """Do not turn a failed engineering or replication check into a quality finding."""
    require(set(outcomes) == set(ENDPOINTS), "missing quality endpoint")
    labels = Counter(entry["decision"] for entry in outcomes.values())
    quality = (
        "excluded"
        if labels["excluded"]
        else "cleared"
        if labels["cleared"] == len(ENDPOINTS)
        else "unresolved"
    )
    timing = all(service[task]["passed"] for task in COUNTS)
    return {
        "quality": quality,
        "replication": repeat["passed"],
        "service": timing,
        "state_and_work": True,
        "all_passed": quality == "cleared" and repeat["passed"] and timing,
    }


def report(folder, model):
    plan = PLANS[model]
    main = read(plan, [folder / "scores.csv"])
    replica = collect(
        model,
        ("dense", plan.candidate, REFERENCE[model]),
        [folder / "replica.csv"],
        REPLICATE,
        replica=True,
    )
    repeat = replication(plan, main, replica)
    detail = diagnostics(folder, model, main, replica)
    times = {
        task: describe(plan, task, main, folder / f"{task}_time.csv") for task in COUNTS
    }
    effects = analyze(plan, main)
    return {
        "model": model,
        "candidate": plan.candidate,
        "documents": COUNTS,
        "decision": decision(effects["quality"], repeat, times),
        "analysis": effects,
        "descriptive": descriptive(main),
        "resources": resources(main),
        "replication": repeat,
        "diagnostics": detail,
        "timing": times,
    }
