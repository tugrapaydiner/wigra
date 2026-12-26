"""Run frozen experiments from the repository root, one process at a time."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

PROTOCOL = Path(__file__).with_name("protocol.json")
RUNNERS = {
    "streams",
    "stream_replica",
    "routing",
    "continuation",
    "oracle",
    "planes",
    "risk",
    "robustness",
    "recurrent",
    "forecast",
    "replay",
    "pricing",
    "stability",
    "ledger",
    "bolt_eval",
    "overwrite",
    "timing",
    "footprint",
}


def protocol():
    return json.loads(PROTOCOL.read_text())


PIVOT_TABLES = ("rwkv_pg", "step_pg", "packet_pg", "pivot_pg", "controls_pg")


def pivot_protocol():
    """Separate PG-19 follow-up, with its own simultaneous error budget."""
    base = protocol()
    original = base["primary"]["rwkv_primary"]
    controls = [
        *original["controls"],
        original["method"],
        "step4",
        "dual4",
        "packet16",
        "branch16x8",
        "adaptive16x8",
    ]
    endpoint = {
        **original,
        "method": "causal16x8",
        "controls": controls,
        "timing": "time_pivot",
    }
    return {
        "inference": {
            **base["inference"],
            "alpha": 0.01,
            "seed": 671219,
            "replicates": 400000,
        },
        "primary": {"pivot_pg": endpoint},
        "suites": {"pivot_pg": base["suites"]["rwkv_pg"]},
    }


SHAPE_METHODS = ("shapeguard", "shaperate", "shapequota", "flatguard", "kivi64")


def shape_protocol():
    """Joint PG-19 family for Bolt fidelity and the separate NLL check."""
    base = protocol()
    replication = base["suites"]["bolt_pg"]
    controls = [*replication["args"]["methods"], *SHAPE_METHODS[1:]]
    return {
        "inference": {
            **base["inference"],
            "alpha": 0.01,
            "seed": 84293,
            "replicates": 400000,
        },
        "primary": {
            "shape_pg": {
                "method": SHAPE_METHODS[0],
                "controls": controls,
                "metric": "kl",
                "margin": 0.05,
                "timing": "time_shape",
            },
            "kivi_pg": {
                "method": "kivi64",
                "controls": ["guarded"],
                "metric": "nll",
                "margin": 0.0,
            },
        },
        "suites": {"shape_pg": replication, "kivi_pg": replication},
    }


def routing_protocol():
    """Interactions of rank transfer and address load, separate from primary tests."""
    return {
        "pairs": [["wigra4", "fixed4"], ["wigra8", "fixed8"], ["matching4", "local4"]],
        "alpha": 0.01,
        "replicates": 200000,
        "seed": 270671,
    }


def load_protocol():
    """Replication on fresh paired seeds after inspecting the 128-seed comparison."""
    return {
        "alpha": 0.01,
        "replicates": 100000,
        "seed": 274363,
        "margin": 0.01,
        "comparisons": [
            ["uneven", "fixed4"],
            ["balanced", "fixed4"],
            ["interaction", "fixed4"],
            ["uneven", "write4"],
            ["uneven", "hamming1"],
        ],
    }


def allocation_protocol():
    """Paired PG-19 comparisons along two fixed sequences of interventions."""
    return {
        "paths": {
            "rwkv_pg": {
                "metric": "nll",
                "methods": ["weighted16", "branch16", "adaptive16", "causal16"],
            },
            "bolt_pg": {
                "metric": "kl",
                "methods": ["fixedquota", "guardstatic", "guardrate", "guarded"],
            },
        },
        "effects": ["first", "second", "forecast", "total", "earlier_minus_forecast"],
        "alpha": 0.01,
        "replicates": 200000,
        "seed": 531611,
    }


def paper_protocol():
    """Domain transfer with matched moving controls, independent of prior tests."""
    # Structural filters apply before model evaluation.
    # fmt: off
    short = {
        22, 42, 46, 112, 171, 214, 237, 240, 299, 303, 311, 316,
        341, 350, 370, 381, 390, 392, 402,
    }
    questions = [
        17, 23, 30, 39, 53, 65, 69, 73, 83, 84, 87, 91,
        113, 122, 124, 126, 133, 142, 146, 154, 162, 183, 184, 199,
        202, 203, 205, 206, 216, 234, 257, 260, 263, 264, 267, 286,
        295, 298, 301, 302, 307, 310, 312, 314, 336, 339, 340, 349,
        375, 376, 379, 382, 385, 386, 395, 398, 399, 411,
    ]
    # fmt: on
    return {
        "articles": sorted(set(range(416)) - short),
        "questions": questions,
        "alpha": 0.01,
        "replicates": 300000,
        "language_seed": 139169,
        "reading_seed": 378661,
        "ppl_margin": 0.005,
        "kl_margin": 0.05,
        "reading": {
            "dense_support": [["support", "dense"], ["replacement", "dense"]],
            "guarded_support": [["support", "guarded"], ["replacement", "guarded"]],
            **{
                method: [["support", "guarded"], ["support", method]]
                for method in ("guardrate", "kivi32", "kivi64")
            },
        },
    }


def paper_suites(base):
    recurrent = base["rwkv_pg"]["args"]
    bolt = base["bolt_pg"]["args"]
    result = {}
    for key, engine, methods in (
        ("rwkv", "native", ["dense", "causal16", "adaptive16"]),
        ("causal", "numpy", ["causal16"]),
        ("adaptive", "numpy", ["adaptive16"]),
    ):
        result["paper_" + key] = {
            "runner": "recurrent",
            "args": {
                **recurrent,
                "split": "papers",
                "engine": engine,
                "methods": methods,
            },
        }
    result["paper_bolt"] = {
        "runner": "bolt_eval",
        "args": {
            **bolt,
            "tasks": ["paper"],
            "methods": ["guarded", "guardrate", "kivi64", "numpyguard", "numpyrate"],
        },
    }
    result["paper_qa"] = {
        "runner": "bolt_eval",
        "args": {
            **bolt,
            "tasks": ["support", "replacement"],
            "seed": 345221,
            "length": 2048,
            "methods": ["guarded", "guardrate", "kivi32", "kivi64"],
        },
    }
    return result


def catalog():
    """Add the follow-up and supplementary comparisons to the frozen program."""
    experiments = protocol()["suites"]
    endpoint = pivot_protocol()["primary"]["pivot_pg"]
    pivot = ["causal16x8", "branch16x8", "adaptive16x8"]
    taken = {*experiments["rwkv_pg"]["args"]["methods"], "step4", "packet16", *pivot}
    controls = [m for m in endpoint["controls"] if m not in taken]
    for name, base, methods in (
        ("pivot_language", "rwkv_primary", pivot),
        ("pivot_ledger", "rwkv_ledger", pivot[:2]),
        ("pivot_pg", "rwkv_pg", pivot),
        ("controls_pg", "rwkv_pg", controls),
        ("time_pivot", "time_rwkv", [endpoint["method"], *endpoint["controls"]]),
        ("memory_pivot", "memory_rwkv", pivot),
        ("packet_stream", "stream_primary", ["packet4", "packet8", "capped4"]),
        (
            "time_packet_stream",
            "time_stream",
            ["wigra4", "capped4", "packet4", "wigra8", "packet8"],
        ),
        ("packet_language", "rwkv_primary", ["packet16"]),
        ("packet_ledger", "rwkv_ledger", ["packet16"]),
        ("packet_pg", "rwkv_pg", ["packet16"]),
        ("time_packet", "time_rwkv", ["causal16", "packet16", "branch16"]),
        ("memory_packet", "memory_rwkv", ["packet16"]),
        ("step_language", "rwkv_primary", ["step4", "dual4"]),
        ("step_ledger", "rwkv_ledger", ["step4"]),
        ("step_pg", "rwkv_pg", ["step4"]),
        ("time_step", "time_rwkv", ["causal16", "branch16", "step4", "dual4"]),
        ("memory_step", "memory_rwkv", ["step4", "dual4"]),
    ):
        parent = experiments[base]
        experiments[name] = {
            "runner": parent["runner"],
            "args": {**parent["args"], "methods": methods},
        }
    experiments["pivot_replica"] = {
        "runner": "recurrent",
        "args": {
            **experiments["rwkv_replica"]["args"],
            "methods": pivot[:2],
            "count": 12,
        },
    }
    experiments["pricing"] = {
        "runner": "pricing",
        "args": experiments["replay"]["args"].copy(),
    }
    experiments["bolt_replica"] = {
        "runner": "bolt_eval",
        "args": {
            **experiments["bolt_pg"]["args"],
            "methods": ["numpyguard", "numpyquota"],
            "count": 32,
        },
    }
    experiments["risk"] = {
        "runner": "risk",
        "args": {
            "first": experiments["stream_primary"]["args"]["first"],
            "count": 32,
            "methods": ["wigra4", "fixed4", "wigra8", "fixed8", "spectral8"],
        },
    }
    experiments["robustness"] = {
        "runner": "robustness",
        "args": {
            "first": experiments["stream_primary"]["args"]["first"],
            "count": 32,
            "methods": ["wigra4", "fixed4", "wigra8", "fixed8", "hamming1", "sign1"],
        },
    }
    family = shape_protocol()["primary"]["shape_pg"]
    for name, parent, methods in (
        ("shape_pg", "bolt_pg", list(SHAPE_METHODS)),
        ("time_shape", "time_bolt", [family["method"], *family["controls"]]),
        ("memory_shape", "memory_bolt", list(SHAPE_METHODS)),
    ):
        source = experiments[parent]
        experiments[name] = {
            "runner": source["runner"],
            "args": {**source["args"], "methods": methods},
        }
    for mode, methods in (
        ("rwkv", ["dense", "torch", "causal16", "branch16"]),
        ("bolt", ["dense", "stock", "guarded", "quota"]),
    ):
        source = experiments[mode + "_pg"]["args"]
        experiments["decode_" + mode] = {
            "runner": "continuation",
            "args": {
                "mode": mode,
                "split": "pg",
                "count": 12,
                "length": source["length"],
                "steps": 24,
                "threads": source["threads"],
                "methods": methods,
            },
        }
    control = experiments["time_stream"]["args"]
    methods = ["wigra4", "fixed4", "packet4", "delta4", "fifo4", "wigra8", "hamming1"]
    experiments["time_unpack"] = {
        "runner": "timing",
        "args": {**control, "methods": [*methods, *("paired_" + m for m in methods)]},
    }
    experiments["stream_replica"] = {
        "runner": "stream_replica",
        "args": {
            "first": 410641,
            "count": 64,
            "methods": ["wigra4", "fixed4", "hamming1", "sign1"],
        },
    }
    methods = ["matching4", "wigra4", "star4", "fixed4", "local4", "sign1", "hamming1"]
    experiments["matching_stream"] = {
        "runner": "streams",
        "args": {
            **experiments["stream_primary"]["args"],
            "methods": methods,
            "first": 827101,
            "count": 128,
        },
    }
    experiments["matching_oracle"] = {
        "runner": "planes",
        "args": experiments["oracle"]["args"].copy(),
    }
    experiments["time_matching"] = {
        "runner": "timing",
        "args": {**control, "methods": methods},
    }
    pairs = routing_protocol()["pairs"]
    experiments["routing"] = {
        "runner": "routing",
        "args": {
            "first": 912743,
            "count": 128,
            "methods": [m for pair in pairs for m in pair]
            + ["axis4", "write4", "delta4", "sign1", "hamming1"],
        },
    }
    experiments["load_replication"] = {
        "runner": "routing",
        "args": {
            "first": 1059231,
            "count": 1536,
            "methods": ["wigra4", "fixed4", "write4", "hamming1"],
        },
    }
    recall = experiments["bolt_recall"]["args"]
    experiments["bolt_overwrite"] = {
        "runner": "overwrite",
        "args": {
            **{
                k: recall[k]
                for k in ("split", "threads", "bits", "length", "seed", "obs")
            },
            "methods": ["dense", "guarded", "kivi32"],
        },
    }
    experiments.update(paper_suites(experiments))
    experiments["stability"] = {
        "runner": "stability",
        "args": experiments["pricing"]["args"].copy(),
    }
    return experiments


def command(spec, data, destination):
    runner = spec["runner"]
    if runner not in RUNNERS:
        raise ValueError("unknown experiment")
    args = [sys.executable, "-m", "bench." + runner]
    if runner not in (
        "streams",
        "oracle",
        "planes",
        "risk",
        "robustness",
        "stream_replica",
        "routing",
    ):
        args.append(str(data))
    args.append(str(destination))
    for name, value in spec["args"].items():
        if value is False:
            continue
        args.append("--" + name.replace("_", "-"))
        if value is not True:
            args.extend(map(str, value if isinstance(value, list) else [value]))
    return args


def run(data, output, selected, show):
    config = catalog()
    names = selected or list(protocol()["suites"])
    if len(names) != len(set(names)) or not set(names) <= set(config):
        raise ValueError("choose distinct suite names from the protocol")
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    for name in names:
        destination = output / f"{name}.csv"
        cmd = command(config[name], data, destination)
        print(shlex.join(cmd), flush=True)
        if show:
            continue
        output.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        subprocess.run(cmd, check=True, env=env)


def parse_runs(parser):
    """Keep the frozen study as default across execution and analysis."""
    parser.add_argument("names", nargs="*", help="default to the frozen protocol")
    parser.add_argument(
        "--all",
        action="store_true",
        help="include the follow-up and all supplementary suites",
    )
    args = parser.parse_args()
    if args.all:
        if args.names:
            parser.error("choose --all or list individual suites")
        args.names = list(catalog())
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--show", action="store_true", help="print commands without running them"
    )
    args = parse_runs(parser)
    run(args.data, args.output, args.names, args.show)
