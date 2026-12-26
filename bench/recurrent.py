"""End-to-end, teacher-forced RWKV-7 language modeling with bounded state."""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wigra import matrix, memory
from wigra.rwkv import RWKV7

from .corpus import streams


def factory(name, budget, stats, quotas=None):
    heads, dim = 32, 64
    if name in ("dense", "int4", "int8"):
        bits = {"dense": 32, "int4": 4, "int8": 8}[name]
        allowance = dim * dim * 4 if bits == 32 else budget
        cell = matrix(heads, dim, dim, budget=heads * allowance, bits=bits)
        if cell.state_bytes != heads * dim * (
            dim * bits // 8 + (4 if bits < 16 else 0)
        ):
            raise ValueError("full matrix does not fit")
        return lambda i: matrix(heads, dim, dim, budget=heads * allowance, bits=bits)
    options = {
        "plane": ("fixed", None, 0),
        "fixed": ("fixed", "full", 0),
        "tuned": ("fixed", "full", 0),
        "spectral": ("spectral", "full", 0),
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
            if name in ("tuned", "anchored", "shrunk")
            else (),
            anchor={"anchored": 1, "shrunk": 3}.get(name, 0),
            friction=2 if name == "stable" else 1,
            relative=power,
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


def evaluate(args):
    torch.set_num_threads(args.threads)
    stats = dict(np.load(args.data / "calibration.npz"))
    quotas = (
        dict(np.load(args.data / "quotas.npz"))
        if set(args.methods) & {"tuned", "anchored", "shrunk"}
        else None
    )
    model = RWKV7(args.data / "RWKV7-G1n-1.5B-20261212", factory("dense", 0, None))
    docs = streams(
        args.data, args.split, model.tokenizer.encode, args.length + 1, count=args.count
    )
    order = np.random.default_rng(276)
    fields = [
        "split",
        "article",
        "method",
        "budget",
        "tokens",
        "correct",
        "nll_sum",
        "second_half_sum",
        "state",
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
                model.set_memory(factory(name, args.budget, stats, quotas))
                state = sum(x.state_bytes for x in model.memory)
                if name != "dense" and state > args.budget * model.layers * model.h:
                    raise ValueError("budget exceeded")
                start = time.perf_counter()
                result = score(model, ids)
                elapsed = time.perf_counter() - start
                writer.writerow(
                    dict(
                        split=args.split,
                        article=doc,
                        method=name,
                        budget=args.budget,
                        state=state,
                        workspace=sum(x.workspace_bytes for x in model.memory),
                        static=sum(x.config_bytes for x in model.memory),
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
        "--split", choices=["train", "validation", "test"], default="validation"
    )
    p.add_argument("--count", type=int)
    p.add_argument("--budget", type=int, default=2304)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--threads", type=int, default=4)
    evaluate(p.parse_args())
