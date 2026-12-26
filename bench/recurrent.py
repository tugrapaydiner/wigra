"""End-to-end, teacher-forced RWKV-7 language modeling with bounded state."""

import argparse
import csv
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wigra import matrix, memory, periodic, row_bytes, subspace
from wigra.rwkv import RWKV7

from .corpus import books, streams
from .costs import LIMITS, check, recurrent_products, refinement


def factory(name, budget, stats, quotas=None, engine="native", compact=False):
    heads, dim = 32, 64
    bound = check(recurrent_products(name, budget, compact), budget, heads)
    name, pivots = refinement(name)
    tag = f"x{pivots}" if pivots > 1 else ""
    allowance_ops = (
        heads * LIMITS[budget] if bound is not None and budget in LIMITS else None
    )

    def predictor(i):
        if not name.startswith(("predict", "causal", "packet")):
            return None
        return stats["coef"][i], stats["gain"][i], stats["eps"]

    if engine in ("numpy", "numpy_ordered"):
        from .replica import Replica

        group = re.fullmatch(
            r"(weighted|hybrid|branch|adaptive|causal|predict)([0-9]+)", name
        )
        if not group:
            raise ValueError("NumPy replication requires a calibrated residual variant")
        core = int(group[2])
        fitted = group[1] in ("branch", "adaptive", "causal")
        transfer = group[1] in ("hybrid", "adaptive", "causal", "predict")
        return lambda i: Replica(
            stats["heads"][i],
            stats["full"][i],
            core,
            budget,
            quotas=quotas[f"{budget}_{core}{tag}"][i] if fitted else None,
            transfer=transfer,
            pivots=pivots,
            forecast=predictor(i),
            compact=compact,
            ordered=engine == "numpy_ordered",
        )
    if name in ("step4", "dual4"):
        from wigra._dual import DualAxis

        if budget != 2304:
            raise ValueError("the fitted dual-axis map requires 2304 bytes per head")
        widths = stats["widths"]
        if name == "dual4":
            widths = np.full_like(widths, 4)
        return lambda i: DualAxis(widths[i], stats["impact"][i], heads * budget)
    if name in ("dense", "int4", "int8"):
        bits = {"dense": 32, "int4": 4, "int8": 8}[name]
        allowance = dim * dim * 4 if bits == 32 else budget
        cell = matrix(heads, dim, dim, budget=heads * allowance, bits=bits)
        if cell.state_bytes != heads * dim * (
            dim * bits // 8 + (4 if bits < 16 else 0)
        ):
            raise ValueError("full matrix does not fit")
        return lambda i: matrix(heads, dim, dim, budget=heads * allowance, bits=bits)
    if name in ("pace", "pace64", "aligned8"):
        bits = 8 if name == "aligned8" else 4
        group = 64 if name == "pace64" else 32
        remaining = heads * (budget - dim * (dim * bits // 8 + dim // group * 2))
        period = 1 + max(0, (remaining - 4) // (heads * dim * 5 * 2))
        return lambda _: periodic(
            heads,
            dim,
            dim,
            bits=bits,
            group=group,
            period=period,
            budget=heads * budget,
        )
    variant = re.fullmatch(
        r"(shared|head|weighted|hybrid|branch|adaptive|causal|predict|packet)([0-9]+)",
        name,
    )
    if variant or name == "core":
        core = int(variant[2]) if variant else min(dim, budget // row_bytes(dim, 8))
        style = variant[1] if variant else "core"
        if not 1 <= core <= dim:
            raise ValueError("invalid fixed subspace size")
        stride = row_bytes(dim, 8) + row_bytes(dim - core, 8) if core < dim else 1
        total = (budget - 4 - core * row_bytes(dim, 8)) * heads // stride
        floor = max(1, total // (2 * heads))

        def split(i):
            frame = stats["shared"][i // 3] if style == "shared" else stats["heads"][i]
            fixed = style in ("shared", "head", "weighted", "branch")
            return subspace(
                frame,
                dim,
                core,
                budget=budget * heads,
                bits=8,
                residual=style != "core",
                compact=compact,
                pivots=pivots,
                policy="fixed" if fixed else "packet" if style == "packet" else "wigra",
                floor=floor,
                cap=min(48, dim - core),
                metric=None if style in ("shared", "head") else stats["full"][i],
                quotas=quotas[f"{budget}_{core}{tag}"][i]
                if style in ("branch", "adaptive", "causal", "packet")
                else (),
                anchor=1 if style in ("adaptive", "causal", "packet") else 0,
                forecast=predictor(i),
                max_products=allowance_ops,
            )

        return split
    options = {
        "plane": ("fixed", None, 0),
        "fixed": ("fixed", "full", 0),
        "tuned": ("fixed", "full", 0),
        "spectral": ("spectral", "full", 0),
        "rebase": ("rebase", None, 0),
        "rebase_tuned": ("rebase", None, 0),
        "unweighted": ("wigra", None, 0),
        "relative": ("wigra", None, 1),
        "query": ("wigra", "query", 0),
        "write": ("write_energy", "full", 0),
        "axis": ("no_rotation", "full", 0),
        "wigra": ("wigra", "full", 0),
        "balanced": ("wigra", "full", 0.5),
        "normalized": ("wigra", "full", 1),
        "anchored": ("wigra", "full", 0),
        "shrunk": ("wigra", "full", 0),
        "stable": ("wigra", "full", 0),
    }
    policy, key, power = options[name]
    floor = (budget - 4) // (2 * (dim + 4)) // 2

    def cell(i):
        return memory(
            heads,
            dim,
            dim,
            budget=heads * budget,
            bits=8,
            cap=48,
            policy=policy,
            metric=stats[key][i] if key else None,
            quotas=quotas[str(budget)][i]
            if name in ("tuned", "anchored", "shrunk", "rebase_tuned")
            else (),
            anchor={"anchored": 1, "shrunk": 3}.get(name, 0),
            friction=2 if name == "stable" else 1,
            relative=power,
            max_products=allowance_ops,
            floor=floor,
        )

    return cell


@torch.inference_mode()
def score(model, ids):
    model.reset()
    tokens = torch.tensor(ids)
    hidden = model.hidden(tokens[:-1])
    parts = []
    correct = 0
    for i in range(0, len(hidden), 128):
        logits = model.logits(hidden[i : i + 128])
        target = tokens[i + 1 : i + 1 + len(logits)]
        parts.append(F.cross_entropy(logits, target, reduction="none"))
        correct += int((logits.argmax(-1) == target).sum())
    nll = torch.cat(parts).double()
    if not nll.isfinite().all():
        raise FloatingPointError("nonfinite log likelihood")
    return {
        "tokens": len(nll),
        "correct": correct,
        "nll_sum": float(nll.sum()),
        "second_half_sum": float(nll[len(nll) // 2 :].sum()),
    }


def calibration(data, methods, compact=False):
    suffix = "-compact" if compact else ""
    stats = dict(np.load(data / "calibration.npz"))
    if any(s.startswith(("causal", "predict", "packet")) for s in methods):
        stats.update(dict(np.load(data / "forecast.npz")))
    if set(methods) & {"step4", "dual4"}:
        stats.update(dict(np.load(data / "stepquant.npz")))
    quotas = {}
    if set(methods) & {"tuned", "anchored", "shrunk", "rebase_tuned"}:
        quotas.update(dict(np.load(data / "quotas.npz")))
    for method in methods:
        name, pivots = refinement(method)
        tag = f"x{pivots}" if pivots > 1 else ""
        match = re.fullmatch(r"(branch|adaptive|causal|packet)([0-9]+)", name)
        if match:
            path = data / f"quotas-{match[2]}{suffix}{tag}.npz"
            with np.load(path) as table:
                quotas.update({k + tag: v for k, v in table.items()})
    return stats, quotas


def evaluate(args):
    torch.set_num_threads(args.threads)
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("duplicate method")
    stats, quotas = calibration(args.data, args.methods, args.compact)
    model = RWKV7(args.data / "RWKV7-G1n-1.5B-20261212", factory("dense", 0, None))
    if args.split in ("papers", "papers-validation"):
        from .papers import passages

        docs = passages(
            args.data,
            model.tokenizer.encode,
            args.length + 1,
            count=args.count,
            split="test" if args.split == "papers" else "validation",
        )
    elif args.split == "pg":
        docs = books(
            args.data, model.tokenizer.encode, args.length + 1, count=args.count
        )
    else:
        docs = streams(
            args.data,
            args.split,
            model.tokenizer.encode,
            args.length + 1,
            count=args.count,
        )
    order = np.random.default_rng(276)
    fields = [
        "split",
        "article",
        "engine",
        "compact",
        "method",
        "budget",
        "tokens",
        "correct",
        "nll_sum",
        "second_half_sum",
        "state",
        "products",
        "workspace",
        "static",
        "shifts",
        "seconds",
    ]
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for doc, ids in docs:
            for name in order.permutation(args.methods):
                model.set_memory(
                    factory(name, args.budget, stats, quotas, args.engine, args.compact)
                )
                state = sum(x.state_bytes for x in model.memory)
                if name != "dense" and state > args.budget * model.layers * model.h:
                    raise ValueError("budget exceeded")
                start = time.perf_counter()
                result = score(model, ids)
                elapsed = time.perf_counter() - start
                native = args.engine == "native"
                if not native:
                    state = sum(cell.peak for cell in model.memory)
                writer.writerow(
                    dict(
                        split=args.split,
                        article=doc,
                        engine=args.engine,
                        compact=int(args.compact),
                        method=name,
                        budget=args.budget,
                        state=state,
                        products=recurrent_products(name, args.budget, args.compact)
                        if native
                        else None,
                        workspace=model.workspace_bytes if native else None,
                        static=sum(x.config_bytes for x in model.memory)
                        if native
                        else None,
                        shifts=model.shift.nbytes,
                        seconds=round(elapsed, 6),
                        **result,
                    )
                )
                f.flush()
                print(
                    doc,
                    name,
                    math.exp(result["nll_sum"] / result["tokens"]),
                    round(elapsed, 2),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument(
        "--split",
        choices=["train", "validation", "test", "pg", "papers", "papers-validation"],
        default="validation",
    )
    p.add_argument(
        "--engine", choices=["native", "numpy", "numpy_ordered"], default="native"
    )
    p.add_argument("--compact", action="store_true")
    p.add_argument("--count", type=int)
    p.add_argument("--budget", type=int, default=2304)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--threads", type=int, default=4)
    evaluate(p.parse_args())
