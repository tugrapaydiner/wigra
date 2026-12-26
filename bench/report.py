"""Compute the paired estimates, descriptive breakdowns and service costs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .domain import paper_effects, reading_effects
from .evidence import FIELDS, dimensions, read, require
from .inference import (
    assess,
    intervals,
    loss_reduction,
    matrix,
    median_band,
    paired_time,
    service,
)
from .suite import (
    PIVOT_TABLES,
    allocation_protocol,
    catalog,
    load_protocol,
    parse_runs,
    pivot_protocol,
    protocol,
    routing_protocol,
    shape_protocol,
)


def ratio(rows, num, den):
    divisor = sum(r[den] for r in rows)
    return sum(r[num] for r in rows) / divisor if divisor else None


def average(rows, k):
    return float(np.mean([r[k] for r in rows]))


def summary(rows, runner):
    def keep(*columns):
        return {k: rows[0][k] for k in columns if all(r[k] == rows[0][k] for r in rows)}

    result = {}
    if runner == "stream_replica":
        result.update(
            **keep("state"),
            probes=sum(r["probes"] for r in rows),
            recall=float(np.mean([r["hits"] / r["probes"] for r in rows])),
            alternate_recall=float(
                np.mean([r["alternate_hits"] / r["probes"] for r in rows])
            ),
            label_agreement=ratio(rows, "same_label", "probes"),
            width_agreement=ratio(rows, "rank_matches", "rank_entries"),
            mean_squared_difference=ratio(rows, "squared_difference", "probes"),
        )
    elif runner == "overwrite":
        n = sum(row["tokens"] for row in rows)
        latest = sum(row["answers"].count("1") for row in rows)
        stale = sum(row["obsolete"].count("1") for row in rows)
        result.update(
            tokens=n,
            latest=latest,
            obsolete=stale,
            other=n - latest - stale,
            latest_log_odds=ratio(rows, "stale_nll_sum", "tokens")
            - ratio(rows, "nll_sum", "tokens"),
            latest_probability=ratio(rows, "latest_probability_sum", "tokens"),
        )
    elif runner == "routing":
        result.update(
            **keep("state", "products", "workspace", "static"),
            probes=sum(row["probes"] for row in rows),
            recall=ratio(rows, "hits", "probes"),
            hot_recall=ratio(rows, "hot_hits", "hot"),
            other_recall=ratio(rows, "hits", "probes") * 2
            - ratio(rows, "hot_hits", "hot"),
            distant_recall=ratio(rows, "far_hits", "far"),
            **{k: average(rows, k) for k in ("early_gap", "middle_gap", "late_gap")},
        )
    elif runner == "streams":
        result.update(
            probes=sum(r["probes"] for r in rows),
            recall=float(np.mean([r["hits"] / r["probes"] for r in rows])),
            pooled_recall=ratio(rows, "hits", "probes"),
            distant_recall=ratio(rows, "far_hits", "far"),
            hot_recall=ratio(rows, "hot_hits", "hot"),
            mean_cosine=ratio(rows, "cosine_sum", "probes"),
            mean_squared_distance=ratio(rows, "error_sum", "probes"),
            transfers_per_token=ratio(rows, "transfers", "length"),
            peak_active=max(r["active_max"] for r in rows),
            **keep("state", "products", "workspace", "static"),
        )
    elif runner in ("recurrent", "bolt_eval", "ledger"):
        result.update(
            tokens=sum(r["tokens"] for r in rows), top1=ratio(rows, "correct", "tokens")
        )
        if runner != "ledger":
            nll = ratio(rows, "nll_sum", "tokens")
            result["nll"] = nll
            if runner == "recurrent" or not rows[0]["answers"]:
                result["perplexity"] = math.exp(nll)
        if runner == "recurrent":
            result.update(
                late_nll=2 * ratio(rows, "second_half_sum", "tokens"),
                **keep("products", "workspace", "static"),
            )
        if runner != "bolt_eval":
            result.update(peak_state=max(r["state"] for r in rows), **keep("shifts"))
        if runner != "recurrent" and rows[0]["answers"]:
            bits = np.array([[int(b) for b in r["answers"]] for r in rows])
            result.update(
                recall=ratio(rows, "matched", "tokens"),
                by_probe=bits.mean(0).tolist(),
                choice_nll=ratio(rows, "choice_nll", "tokens"),
            )
        if runner == "bolt_eval":
            result.update(
                kl=ratio(rows, "kl_sum", "tokens"),
                agreement=ratio(rows, "agree", "tokens"),
            )
            for key in (
                "global_bytes",
                "prefix_bytes",
                "decode_bytes",
                "encode_products",
                "read_products",
            ):
                if rows[0][key] is not None:
                    result["mean_" + key] = average(rows, key)
                    result["max_" + key] = max(r[key] for r in rows)
            for key in ("retained", "ranks", "bitplanes"):
                if rows[0][key] is not None and (
                    key != "ranks" or any(sum(r[key]) for r in rows)
                ):
                    result["mean_" + key] = np.mean(
                        [r[key] for r in rows], axis=0
                    ).tolist()
    elif runner == "robustness":
        result.update(
            probes=sum(r["probes"] for r in rows),
            max_read_error=max(r["roundoff"] for r in rows),
            max_change=max(r["max_change"] for r in rows),
            **{
                k: float(np.mean([r[k] / r["probes"] for r in rows]))
                for k in ("hits", "center", "safe_10", "safe_20", "survived")
            },
        )
    elif runner == "continuation":
        result.update(
            steps=sum(r["steps"] for r in rows),
            **{
                k: ratio(rows, k, "steps")
                for k in (
                    "block_nll",
                    "single_nll",
                    "block_kl",
                    "single_kl",
                    "layout_kl",
                    "block_agree",
                    "single_agree",
                    "layout_agree",
                )
            },
            **{k: max(r[k] for r in rows) for k in ("block_max", "single_max")},
        )
    elif runner == "risk":
        fields = ("free", "pool", "occupied", "widths", "policy", "observed")
        result.update(
            probes=sum(r["probes"] for r in rows),
            max_read_error=max(r["roundoff"] for r in rows),
            **keep("capacity"),
            **{k: ratio(rows, k, "probes") for k in fields},
        )
    elif runner == "planes":
        result.update(
            {k: sum(row[k] for row in rows) for k in FIELDS["planes"].split()[2:]}
        )
    elif runner == "oracle":
        result.update(
            decisions=sum(r["decisions"] for r in rows),
            transfers=sum(r["transfers"] for r in rows),
            **{
                k: sum(r[k] for r in rows)
                for k in (
                    "wigra_cost",
                    "oracle_cost",
                    "stay_cost",
                    "wigra_future",
                    "oracle_future",
                    "stay_future",
                )
            },
        )
        valid = [r for r in rows if r["spearman"] is not None]
        result["mean_spearman"] = average(valid, "spearman") if valid else None
        result["correlations"] = len(valid)
    elif runner == "replay":
        result.update(
            {
                k: sum(r[k] for r in rows)
                for k in (
                    "decisions",
                    "transfers",
                    "changed",
                    "stay",
                    "static",
                    "causal",
                    "hindsight",
                )
            }
        )
    elif runner in ("pricing", "stability"):
        fields = FIELDS[runner].split()
        result.update(
            {k: sum(r[k] for r in rows) for k in fields[fields.index("decisions") :]}
        )
    elif runner == "forecast":
        result.update(
            {
                k: sum(r[k] for r in rows)
                for k in ("count", "causal_sse", "fixed_sse", "cross", "prediction_ss")
            }
        )
        result["relative_mse_reduction"] = (
            1 - result["causal_sse"] / result["fixed_sse"]
        )
    return result


def timing(rows, method):
    selected = [r for r in rows.values() if r["method"] == method]
    steps = np.asarray([r["step_ns"] for r in selected]) * 1e-6
    result = {
        "rounds": len(selected),
        "steps_per_round": steps.shape[1],
        "median_step_ms": float(np.median(steps)),
        "p95_step_ms": float(np.quantile(steps, 0.95)),
        "median_prefill_ms": float(
            np.median([r["prefill_ns"] for r in selected]) * 1e-6
        ),
        "median_encode_ms": float(np.median([r["encode_ns"] for r in selected]) * 1e-6),
        "max_state": max(r["state"] for r in selected),
        "workspace": selected[0]["workspace"],
        "static": selected[0]["static"],
    }
    if selected[0]["mode"] != "codec":
        result["service_ms"] = service(rows, method) * 1e-6
        # Truncate the actual timed continuation. Longer contexts and
        # later positions would need a new measurement.
        start = np.array([r["prefill_ns"] + r["encode_ns"] for r in selected])
        elapsed = np.cumsum([r["step_ns"] for r in selected], axis=1) + start[:, None]
        result["service_by_length_ms"] = {
            str(k): float(np.median(elapsed[:, k - 1] / k) * 1e-6)
            for k in sorted({1, 4, 8, 16, 32, 64, steps.shape[1]})
            if k <= steps.shape[1]
        }
        require(
            result["service_by_length_ms"][str(steps.shape[1])] == result["service_ms"],
            "different full-length service estimates",
        )
    if selected[0]["batch_ns"] is not None:
        n = selected[0]["length"]
        if selected[0]["mode"] == "affine":
            n += steps.shape[1]
        result["median_batch_ms_per_token"] = float(
            np.median([r["batch_ns"] for r in selected]) * 1e-6 / n
        )
    return result


def describe(rows, spec):
    runner = spec["runner"]
    units, strata, methods = dimensions(spec)
    if runner == "timing":
        return {m: timing(rows, m) for m in methods}
    if runner == "footprint":
        return {m: rows[0, "", m] for m in methods}

    def group(parts):
        if methods == [""] or runner in ("replay", "pricing", "stability"):
            return summary(
                [rows[u, s, methods[0]] for u in units for s in parts], runner
            )
        return {
            m: summary([rows[u, s, m] for u in units for s in parts], runner)
            for m in methods
        }

    result = {"units": len(units), "overall": group(strata)}
    if len(strata) > 1:
        result["strata"] = {str(s): group([s]) for s in strata}
    return result


def replication(specs, tables, primary, replica, methods):
    # Descriptive, pointwise intervals on fresh books. Compare engines on
    # exactly the same subset, retaining guards against unpaired results.
    full = specs[primary]
    subset = specs[replica]
    native = tables[primary]
    numpy = tables[replica]
    observations = [
        matrix(native, full, methods, "nll"),
        matrix(native, subset, methods, "nll"),
        matrix(numpy, subset, methods, "nll"),
    ]
    results = {}
    for name, y in zip(
        ("native", "native_subset", "numpy_subset"), observations, strict=True
    ):
        diff = y[:, 1:] - y[:, 0:1]
        ci = intervals(diff, 0.025, 100000, 38172, bounded=False)["envelope"]
        results[name] = {
            "units": len(y),
            "ppl": dict(zip(methods, np.exp(y.mean(0)).tolist(), strict=True)),
            "nll_advantage": {
                m: {"mean": float(diff[:, j].mean()), "interval_95": ci[:, j].tolist()}
                for j, m in enumerate(methods[1:])
            },
        }
    results["mean_absolute_nll_difference"] = dict(
        zip(
            methods,
            np.abs(observations[1] - observations[2]).mean(0).tolist(),
            strict=True,
        )
    )
    return results


def replicate_cache(tables, specs):
    subset = specs["bolt_replica"]
    native = tables["bolt_pg"]
    numpy = tables["bolt_replica"]
    names = ["guarded", "quota"]
    copies = ["numpyguard", "numpyquota"]
    y = matrix(native, subset, names, "kl")
    z = matrix(numpy, subset, copies, "kl")
    out = {"units": len(y)}
    for u in dimensions(subset)[0]:
        require(
            all(
                native[u, "pg", "dense"][k] == numpy[u, "pg", "dense"][k]
                for k in ("nll_sum", "tokens", "correct", "global_bytes")
            ),
            "different dense reference",
        )
    for label, x in (("native", y), ("numpy", z)):
        advantage = x[:, 1:2] - x[:, 0:1]
        ci = intervals(advantage, 0.025, 100000, 38172, bounded=False)["envelope"]
        out[label] = {
            "mean_kl": dict(zip(names, x.mean(0).tolist(), strict=True)),
            "guarded_advantage": float(advantage.mean()),
            "interval_95": ci[:, 0].tolist(),
        }
    out["mean_absolute_kl_difference"] = dict(
        zip(names, np.abs(y - z).mean(0).tolist(), strict=True)
    )
    for key in ("ranks", "bitplanes", "global_bytes"):
        same = [
            int(native[u, "pg", a][key] == numpy[u, "pg", b][key])
            for u in dimensions(subset)[0]
            for a, b in zip(names, copies, strict=True)
        ]
        out[key + "_match_fraction"] = float(np.mean(same))
    return out


def risk_analysis(tables, specs):
    """Decompose the difference in conditional risk on paired seeds."""
    rows = tables["risk"]
    units, cases, methods = dimensions(specs["risk"])
    for key, row in rows.items():
        if "stream_primary" in tables:
            base = tables["stream_primary"][key]
            require(
                row["probes"] == base["probes"]
                and row["hits"] == base["hits"]
                and math.isclose(row["observed"], base["error_sum"], rel_tol=1.0e-7),
                "different stream trajectories",
            )
        anchor = rows[key[0], key[1], "fixed" + key[2][-1]]
        require(
            all(row[x] == anchor[x] for x in ("pool", "free", "probes", "capacity")),
            "different comparator bounds",
        )
    fields = ("unused", "allocation", "at_widths", "total")

    def errors(unit, case, name):
        r = rows[unit, case, name]
        return (
            np.array(
                [
                    r["occupied"] - r["pool"],
                    r["widths"] - r["occupied"],
                    r["policy"] - r["widths"],
                    r["policy"],
                ]
            )
            / r["probes"]
        )

    means = {
        m: np.array([[errors(u, c, m) for c in cases] for u in units]).mean(1)
        for m in methods
    }
    result = {}
    for suffix in ("4", "8"):
        diff = means["fixed" + suffix] - means["wigra" + suffix]
        require(
            np.allclose(diff[:, :3].sum(1), diff[:, 3]),
            "inconsistent risk decomposition",
        )
        band = intervals(diff, 0.025, 100000, 37281, bounded=False)["envelope"]
        result["wigra" + suffix + "_advantage"] = {
            k: {"mean": float(diff[:, i].mean()), "interval_95": band[:, i].tolist()}
            for i, k in enumerate(fields)
        }
    return result


def fidelity_tradeoff(plan, rows):
    """Post hoc language modeling contrasts for the cache fidelity experiment."""
    endpoint = plan["primary"]["bolt_primary"]
    methods = [*endpoint["controls"], "dense"]
    x = matrix(
        rows, plan["suites"]["bolt_primary"], [endpoint["method"], *methods], "nll"
    )
    delta = x[:, 1:] - x[:, :1]
    # Keep all original controls, including those with poor dense fidelity.
    bands = intervals(delta, 0.05 / (2 * len(methods)), 100000, 42972, bounded=False)
    return {
        "method": endpoint["method"],
        "units": len(x),
        "controls": {
            name: {
                "nll_advantage": float(delta[:, i].mean()),
                "interval_95_family": bands["envelope"][:, i].tolist(),
                "lower_control_nll": int((delta[:, i] < 0).sum()),
                "ties": int((delta[:, i] == 0).sum()),
            }
            for i, name in enumerate(methods)
        },
    }


def stream_replication(rows, spec):
    """Descriptive comparisons across new seeds and independent readers."""
    units, cases, methods = dimensions(spec)
    scores = []
    for field in ("hits", "alternate_hits"):
        x = np.array(
            [
                [
                    [rows[u, c, m][field] / rows[u, c, m]["probes"] for m in methods]
                    for c in cases
                ]
                for u in units
            ]
        )
        scores.append(x.mean(1))
    result = {
        "units": len(units),
        "mean_absolute_seed_difference": dict(
            zip(methods, np.abs(scores[0] - scores[1]).mean(0).tolist(), strict=True)
        ),
    }
    for engine, x in zip(("native", "numpy"), scores, strict=True):
        delta = x[:, :1] - x[:, 1:]
        bands = intervals(delta, 0.025, 100000, 12642, bounded=True)
        result[engine] = {
            name: {
                "advantage": float(delta[:, j].mean()),
                "interval_95": bands["envelope"][:, j].tolist(),
            }
            for j, name in enumerate(methods[1:])
        }
    return result


def routing_effects(rows, spec):
    """Estimate transfer gain under uneven load and its change across routes."""
    plan = routing_protocol()
    units, _, _ = dimensions(spec)
    contrasts = []
    for target, fixed in plan["pairs"]:

        def gains(case, a=target, b=fixed):
            return np.array(
                [
                    (rows[u, case, a]["hits"] - rows[u, case, b]["hits"])
                    / rows[u, case, a]["probes"]
                    for u in units
                ]
            )

        uneven = gains("uneven")
        contrasts.extend((uneven, uneven - gains("balanced")))
    # Each contrast contributes two population summaries. Bound the
    # interaction by two before inverting the same bets as in the primary study.
    scale = np.tile([1.0, 2.0], len(plan["pairs"]))
    tail = plan["alpha"] / (4 * len(contrasts))
    x = np.column_stack(contrasts)
    bands = intervals(x / scale, tail, plan["replicates"], plan["seed"], bounded=True)
    median = median_band(x, tail)
    result = {}
    for i, (target, fixed) in enumerate(plan["pairs"]):
        effects = {"control": fixed}
        for j, name in enumerate(("uneven", "interaction"), 2 * i):
            effects[name] = {
                "mean": float(x[:, j].mean()),
                **{k: (b[:, j] * scale[j]).tolist() for k, b in bands.items()},
                "median": float(np.median(x[:, j])),
                "median_interval": median[:, j].tolist(),
                "positive_seeds": int(np.sum(x[:, j] > 0)),
            }
        result[target] = effects
    return {
        "units": len(units),
        "family_coverage": 1 - plan["alpha"],
        "effects": result,
    }


def load_replication(rows, spec):
    """Simultaneous mean effects of four-bit transfers, by seed."""
    plan = load_protocol()
    units, _, _ = dimensions(spec)

    def recall(case, method):
        return np.array(
            [
                rows[u, case, method]["hits"] / rows[u, case, method]["probes"]
                for u in units
            ]
        )

    contrasts = []
    scales = []
    for case, method in plan["comparisons"]:
        if case == "interaction":
            delta = recall("uneven", "wigra4") - recall("uneven", method)
            delta -= recall("balanced", "wigra4") - recall("balanced", method)
            scales.append(2)
        else:
            delta = recall(case, "wigra4") - recall(case, method)
            scales.append(1)
        contrasts.append(delta)
    values = np.column_stack(contrasts)
    tail = plan["alpha"] / (2 * len(contrasts))
    bands = intervals(
        values / scales, tail, plan["replicates"], plan["seed"], bounded=True
    )
    margin = plan["margin"]
    output = {}
    for j, (case, method) in enumerate(plan["comparisons"]):
        limits = {k: (b[:, j] * scales[j]).tolist() for k, b in bands.items()}
        lo, hi = limits["envelope"]
        if case == "balanced":
            passes = lo > -margin and hi < margin
            refuted = lo > margin or hi < -margin
        else:
            passes = lo > margin
            refuted = hi < margin
        output[case + "_" + method] = {
            "mean": float(values[:, j].mean()),
            **limits,
            "decision": "passes" if passes else "refuted" if refuted else "unresolved",
        }
    return {
        "units": len(units),
        "family_coverage": 1 - plan["alpha"],
        "margin": margin,
        "effects": output,
    }


def allocation_effects(tables, specs):
    """Keep the same book together across checkpoints and interventions."""
    plan = allocation_protocol()
    blocks = []
    order = None
    for name, path in plan["paths"].items():
        ids = dimensions(specs[name])[0]
        if order is None:
            order = ids
        require(ids == order, "unpaired book collections")
        losses = matrix(tables[name], specs[name], path["methods"], path["metric"])
        steps = losses[:, :-1] - losses[:, 1:]
        total = losses[:, 0] - losses[:, -1]
        blocks.append(np.column_stack([steps, total, total - 2 * steps[:, -1]]))
    x = np.column_stack(blocks)
    tail = plan["alpha"] / (2 * x.shape[1])
    bands = intervals(x, tail, plan["replicates"], plan["seed"], bounded=False)
    results = {}
    for i, name in enumerate(plan["paths"]):
        panel = {}
        for j, term in enumerate(plan["effects"], i * len(plan["effects"])):
            panel[term] = {
                "mean": float(x[:, j].mean()),
                "positive": int((x[:, j] > 0).sum()),
                **{k: v[:, j].tolist() for k, v in bands.items()},
            }
        results[name] = panel
    return {"units": len(x), "family_coverage": 1 - plan["alpha"], "effects": results}


def forecast_effects(tables, specs):
    """Keep every layer and overlapping forecast horizon in its article."""
    units, layers, methods = dimensions(specs["replay"])
    require(units == dimensions(specs["forecast"])[0], "unpaired forecast articles")
    pairs = 2 * (2 + len(layers))
    alpha, replicates, seed = 0.05, 100000, 235381

    def compare(reference, live):
        return loss_reduction(reference, live, alpha / (2 * pairs), replicates, seed)

    forecast = [tables["forecast"][i, "", ""] for i in units]
    effects = {
        "sensitivity": compare(
            [r["fixed_sse"] for r in forecast], [r["causal_sse"] for r in forecast]
        )
    }
    replay = tables["replay"]

    def losses(field):
        return np.array(
            [[replay[i, j, methods[0]][field] for j in layers] for i in units]
        )

    reference, live = losses("static"), losses("causal")
    effects["future"] = compare(reference.sum(1), live.sum(1))
    for j, layer in enumerate(layers):
        effects[f"layer_{layer}"] = compare(reference[:, j], live[:, j])
    return {
        "units": len(units),
        "comparisons": pairs,
        "alpha": alpha,
        "replicates": replicates,
        "seed": seed,
        "effects": effects,
    }


def retention(tables, specs):
    """When do per-request state savings cover the extra shared tables?"""
    result = {}
    for name, rows in tables.items():
        if specs[name]["runner"] != "footprint":
            continue
        mode = specs[name]["args"]["mode"]
        group = "memory_" + mode
        if group not in tables:
            continue
        dense = tables[group][0, "", "dense"]
        for (_, _, m), r in rows.items():
            if m == "dense":
                continue
            require(
                all(
                    r[k] == dense[k]
                    for k in ("model", "weight_storage", "length", "steps")
                ),
                "incompatible retained state comparisons",
            )
            saved = dense["state"] - r["state"]
            additional = r["static"] - dense["static"]
            result.setdefault(mode, {})[m] = {
                "saved_per_request": saved,
                "extra_shared_bytes": additional,
                "saved_one_request": saved - additional,
                "minimum_requests_to_save": max(1, additional // saved + 1)
                if saved > 0
                else None,
            }
    return result


def analyze(directory, names):
    plan = protocol()
    selected = names or list(plan["suites"])
    specs = catalog()
    require(
        len(set(selected)) == len(selected) and set(selected) <= set(specs),
        "unknown or repeated suite",
    )
    tables = {name: read(directory, name) for name in selected}
    result = {
        "version": plan["version"],
        "suites": {name: describe(rows, specs[name]) for name, rows in tables.items()},
    }
    primary = {}
    for name, item in plan["primary"].items():
        if name in tables:
            primary[name] = assess(plan, name, tables[name], tables.get(item["timing"]))
    if primary:
        result["primary"] = primary
    if set(primary) == set(plan["primary"]) and all(
        "service_passes" in v for v in primary.values()
    ):
        quality = [v["quality"] for v in primary.values()]
        result["decision"] = {
            "quality": "refuted"
            if "refuted" in quality
            else "passes"
            if set(quality) == {"passes"}
            else "unresolved",
            "all_service_checks_pass": all(
                v["service_passes"] for v in primary.values()
            ),
        }
    if {"rwkv_pg", "rwkv_replica"} <= tables.keys():
        result["replication"] = replication(
            specs,
            tables,
            "rwkv_pg",
            "rwkv_replica",
            ["causal16", "branch16", "branch24"],
        )
    extra = {}
    if {"paper_rwkv", "paper_causal", "paper_adaptive", "paper_bolt"} <= tables.keys():
        extra["paper_language"] = paper_effects(tables)
    if "paper_qa" in tables:
        extra["paper_qa"] = reading_effects(tables["paper_qa"])
    retained = retention(tables, specs)
    if retained:
        extra["retained_bytes"] = retained
    if {"bolt_overwrite", "bolt_recall"} <= tables.keys():
        for (unit, case, m), row in tables["bolt_overwrite"].items():
            if case == "intact":
                observed = tables["bolt_recall"][unit, "overwrite", m]
                require(
                    row["answers"] == observed["answers"]
                    and math.isclose(
                        row["nll_sum"],
                        observed["nll_sum"],
                        rel_tol=1.0e-7,
                        abs_tol=1.0e-7,
                    ),
                    "overwrite replay differs from the original",
                )
    if "routing" in tables:
        extra["routing"] = routing_effects(tables["routing"], specs["routing"])
    if "load_replication" in tables:
        extra["load_replication"] = load_replication(
            tables["load_replication"], specs["load_replication"]
        )
    if "stream_replica" in tables:
        extra["stream_replication"] = stream_replication(
            tables["stream_replica"], specs["stream_replica"]
        )
    if "bolt_primary" in tables:
        extra["bolt_nll"] = fidelity_tradeoff(plan, tables["bolt_primary"])
    if allocation_protocol()["paths"].keys() <= tables.keys():
        extra["allocation"] = allocation_effects(tables, specs)
    if "risk" in tables:
        extra["risk"] = risk_analysis(tables, specs)
    if {"forecast", "replay"} <= tables.keys():
        extra["forecast_effects"] = forecast_effects(tables, specs)
    if set(PIVOT_TABLES) <= tables.keys():
        plan2 = pivot_protocol()
        endpoint = plan2["primary"]["pivot_pg"]
        methods = [endpoint["method"], *endpoint["controls"]]
        pooled = {}
        for key in PIVOT_TABLES:
            for index, row in tables[key].items():
                require(index not in pooled, "duplicate follow-up scores")
                pooled[index] = row
        require(
            len(set(methods)) == len(methods)
            and {k[-1] for k in pooled} == {"dense", *methods},
            "incomplete follow-up panel",
        )
        extra["pivot_pg"] = assess(plan2, "pivot_pg", pooled, tables.get("time_pivot"))
    if {"pivot_pg", "pivot_replica"} <= tables.keys():
        extra["pivot_replication"] = replication(
            specs, tables, "pivot_pg", "pivot_replica", ["causal16x8", "branch16x8"]
        )
    for name, base in (
        ("pivot_language", "rwkv_primary"),
        ("pivot_ledger", "rwkv_ledger"),
        ("step_language", "rwkv_primary"),
        ("step_ledger", "rwkv_ledger"),
        ("step_pg", "rwkv_pg"),
        ("packet_language", "rwkv_primary"),
        ("packet_ledger", "rwkv_ledger"),
        ("packet_pg", "rwkv_pg"),
    ):
        if name in tables and base in tables:
            unit_spec = specs[base]
            methods = specs[name]["args"]["methods"]
            metric = "recall" if name.endswith("_ledger") else "nll"
            y = matrix(tables[base], unit_spec, ["causal16"], metric)
            z = matrix(tables[name], unit_spec, methods, metric)
            diff = y - z if metric == "recall" else z - y
            ci = intervals(diff, 0.025, 100000, 38172, bounded=metric == "recall")[
                "envelope"
            ]
            extra[name] = {
                "metric": metric,
                "units": len(y),
                "causal16_advantage": {
                    m: {
                        "mean": float(diff[:, i].mean()),
                        "interval_95": ci[:, i].tolist(),
                    }
                    for i, m in enumerate(methods)
                },
            }
    if "pricing" in tables:
        units, layers, methods = dimensions(specs["pricing"])
        data = tables["pricing"]
        if "stability" in tables:
            for key, row in data.items():
                other = tables["stability"][key]
                require(
                    row["decisions"] == other["decisions"]
                    and row["revised"] == other["revised"]
                    and math.isclose(
                        row["forecast_packet"],
                        other["forecast_packet"],
                        rel_tol=1e-10,
                        abs_tol=1e-12,
                    ),
                    "sensitivity analysis used different prices",
                )
        if "replay" in tables:
            for key, row in data.items():
                other = tables["replay"][key]
                for k, m in (
                    ("decisions", "decisions"),
                    ("future_plane", "causal"),
                    ("future_stay", "stay"),
                    ("hindsight", "hindsight"),
                ):
                    require(
                        math.isclose(row[k], other[m], rel_tol=1e-7, abs_tol=1e-10),
                        "different replay trajectories",
                    )
        results = {}
        for prefix, cols in (
            ("forecast", ["plane", "stay"]),
            ("future", ["plane", "unanchored", "stay"]),
        ):

            def loss(u, name, p=prefix):
                batch = [data[u, l, methods[0]] for l in layers]
                return sum(r[p + "_" + name] for r in batch) / sum(
                    r["decisions"] for r in batch
                )

            diff = np.array(
                [[loss(u, c) - loss(u, "packet") for c in cols] for u in units]
            )
            ci = intervals(diff, 0.025, 100000, 38172, bounded=False)["envelope"]
            results[prefix + "_packet_advantage"] = {
                c: {"mean": float(diff[:, i].mean()), "interval_95": ci[:, i].tolist()}
                for i, c in enumerate(cols)
            }
        extra["pricing"] = results
    if {"oracle", "matching_oracle"} <= tables.keys():
        for index, row in tables["matching_oracle"].items():
            original = tables["oracle"][index]
            require(
                row["decisions"] == original["decisions"]
                and original["oracle_cost"] <= row["complete_cost"] + 1e-5
                and all(
                    math.isclose(row[k], original[k], rel_tol=1e-7, abs_tol=1e-9)
                    for k in ("wigra_cost", "wigra_future")
                ),
                "different local oracle trajectories",
            )
    if "matching_stream" in tables:
        spec = specs["matching_stream"]
        methods = spec["args"]["methods"]
        y = matrix(tables["matching_stream"], spec, methods, "recall")
        x = y[:, :1] - y[:, 1:]
        bands = intervals(x, 0.005 / x.shape[1], 100000, 119773, bounded=True)
        extra["matching_stream"] = {
            "metric": "recall",
            "units": len(y),
            "method": methods[0],
            "family_coverage": 0.99,
            "advantage": {
                m: {
                    "mean": float(x[:, i].mean()),
                    **{k: b[:, i].tolist() for k, b in bands.items()},
                }
                for i, m in enumerate(methods[1:])
            },
        }
    if {"stream_primary", "packet_stream"} <= tables.keys():
        base = specs["stream_primary"]
        y = matrix(tables["stream_primary"], base, ["wigra4", "wigra8"], "recall")
        z = matrix(
            tables["packet_stream"], base, ["packet4", "packet8", "capped4"], "recall"
        )
        diff = z[:, [0, 1, 0]] - np.column_stack((y, z[:, 2]))
        ci = intervals(diff, 0.025, 100000, 38172, bounded=True)["envelope"]
        extra["packet_stream"] = {
            "metric": "recall",
            "units": len(y),
            "packet_advantage": {
                m: {
                    "mean": float(diff[:, i].mean()),
                    "interval_95": ci[:, i].tolist(),
                }
                for i, m in enumerate(("wigra4", "wigra8", "capped4"))
            },
        }
    if {"stream_primary", "robustness"} <= tables.keys():
        for key, row in tables["robustness"].items():
            other = tables["stream_primary"][key]
            require(
                row["hits"] == other["hits"] and row["probes"] == other["probes"],
                "different original retrieval scores",
            )
    if {"bolt_pg", "shape_pg"} <= tables.keys():
        native, refined = tables["bolt_pg"], tables["shape_pg"]
        for unit in dimensions(specs["shape_pg"])[0]:
            for shaped, original in (
                ("dense", "dense"),
                ("shapeguard", "guarded"),
                ("shaperate", "guardrate"),
                ("flatguard", "guarded"),
                ("shapequota", "quota"),
            ):
                a = refined[unit, "pg", shaped]
                b = native[unit, "pg", original]
                fields = (
                    "ranks",
                    "bitplanes",
                    "global_bytes",
                    "prefix_bytes",
                    "decode_bytes",
                    "tokens",
                )
                if shaped == "dense":
                    fields += ("correct", "nll_sum")
                require(
                    all(a[k] == b[k] for k in fields), "different prefix or allocation"
                )
        plan_cache = shape_protocol()
        combined = native | refined
        extra["shape_pg"] = assess(
            plan_cache, "shape_pg", combined, tables.get("time_shape")
        )
        extra["kivi_pg"] = assess(plan_cache, "kivi_pg", combined)
    for mode in ("rwkv", "bolt"):
        name, origin = "decode_" + mode, mode + "_pg"
        if name in tables and origin in tables:
            scope = "" if mode == "rwkv" else "pg"
            for (unit, _, method), row in tables[name].items():
                if method in ("stock", "torch"):
                    continue
                earlier = tables[origin][unit, scope, method]
                require(
                    row["full_correct"] == earlier["correct"]
                    and math.isclose(row["full_nll"], earlier["nll_sum"], rel_tol=1e-7),
                    "inconsistent block execution",
                )
    if "time_unpack" in tables:
        rows = tables["time_unpack"]
        extra["unpack_ratio"] = {
            name: paired_time(rows, "paired_" + name, name)
            for name in dimensions(specs["time_unpack"])[2]
            if not name.startswith("paired_")
        }
    if {"bolt_pg", "bolt_replica"} <= tables.keys():
        extra["bolt_replication"] = replicate_cache(tables, specs)
    if extra:
        result["supplementary"] = extra
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parse_runs(parser)
    result = analyze(args.directory, args.names)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.out.open("x") as f:
        f.write(text)
    for name, data in result.get("primary", {}).items():
        print(name, data["units"], data["best_control"], data["quality"])
    if "decision" in result:
        print(result["decision"])
