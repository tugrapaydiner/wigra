"""Paired text and associative evaluations on the NVIDIA Bolt checkpoint."""

import argparse
import csv
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wigra.bolt import Cursor, Prefix, load, logits, prefill
from wigra.cache import compress
from wigra.directions import project
from wigra.rate import RateKV
from wigra.spectral import Profile

from . import tasks
from .assets import BOLT
from .costs import bolt_products

ALTERNATE = {"numpyguard", "numpyrate", "numpyquota"}

BASIS = {
    "shapeguard": {"reserve": 0.9, "downstream": True, "shaping": 0.25},
    "shaperate": {
        "reserve": 0.9,
        "downstream": True,
        "policy": "prior",
        "shaping": 0.25,
    },
    "flatguard": {"reserve": 0.9, "downstream": True, "shaping": 0.0},
    "shapequota": {"policy": "fixed", "shaping": 0.25},
    "direction": {},
    "guarded": {"reserve": 0.9, "downstream": True},
    "guardrate": {"reserve": 0.9, "downstream": True, "policy": "prior"},
    "guardstatic": {"reserve": 0.9, "downstream": True, "policy": "static"},
    "directguard": {"reserve": 0.9, "downstream": True},
    "fixedquota": {"reserve": 1.0, "policy": "static"},
    "localrate": {"reserve": 1.0, "policy": "prior"},
    "guided": {"downstream": True},
    "direct": {"downstream": True},
    "directquota": {"policy": "fixed"},
    "rate": {"policy": "prior", "downstream": True},
    "fitted": {"policy": "static", "downstream": True},
    "observed": {"mix": 1.0},
    "quota": {"policy": "fixed"},
    "static": {"policy": "static"},
    "magnitude": {"policy": "energy"},
    "prior": {"policy": "prior"},
    "uniform": {"policy": "uniform"},
    "nosinks": {"sinks": 0},
}


def parameters(args, budget):
    transform = (
        torch.load(args.data / "transform.pt", weights_only=True)
        if set(args.methods) & (BASIS.keys() | ALTERNATE)
        else None
    )
    if {"numpyguard", "numpyrate"}.intersection(args.methods) or any(
        BASIS.get(name, {}).get("downstream") for name in args.methods
    ):
        for key, value in torch.load(
            args.data / "response.pt", weights_only=True
        ).items():
            transform[key]["response"] = value
    svd = None
    if "cobra" in args.methods:
        frames = torch.load(args.data / "cobra.pt", weights_only=True)
        svd = Profile(frames, args.length, budget)
    return transform, svd


def compress_method(name, dense, q, budget, transform=None, svd=None):
    if name == "dense":
        return dense
    if name in ALTERNATE:
        from .bolt_replica import Memory

        return Prefix(
            dense.length,
            dense.local,
            Memory(
                dense.global_kv.pairs,
                q,
                transform,
                budget,
                guarded=name != "numpyquota",
                prior_only=name == "numpyrate",
            ),
        )
    if name == "cobra":
        return Prefix(dense.length, dense.local, svd.encode(dense.global_kv.pairs))
    if name == "rdkv":
        return Prefix(
            dense.length, dense.local, RateKV(dense.global_kv.pairs, q, budget)
        )
    if name in BASIS:
        packed = project(
            dense.global_kv.pairs, q, transform, budget=budget, **BASIS[name]
        )
        return Prefix(
            dense.length, dense.local, packed, direct=name.startswith("direct")
        )
    options = {
        "wigra": {"policy": "wigra"},
        "mixed": {"policy": "wigra", "prior": 0.5},
        "fixed": {"policy": "fixed"},
        "mass": {"policy": "mass"},
        "energy": {"policy": "energy"},
        "turbo2": {"policy": "turbo", "bits": 2},
        "turbo3": {"policy": "turbo", "bits": 3},
        "center2": {"policy": "centered", "bits": 2},
        "center3": {"policy": "centered", "bits": 3},
        "sink3": {"policy": "centered", "bits": 3, "leading": True},
        "sink2": {"policy": "centered", "bits": 2, "leading": True},
        "turbo3sink": {"policy": "turbo", "bits": 3, "leading": True},
        "kivi32": {"policy": "kivi", "group": 32},
        "kivi64": {"policy": "kivi", "group": 64},
        "page": {"policy": "page", "group": 128},
        "snap": {"policy": "snap"},
        "sinks": {"policy": "sinks"},
        "attention": {"policy": "attention"},
    }
    packed = compress(dense.global_kv.pairs, q, budget=budget, **options[name])
    return Prefix(dense.length, dense.local, packed)


def measure(model, sample, prompt):
    ids = sample.suffixes
    steps = len(ids[0])
    cursor = Cursor(prompt, steps, len(ids))
    start = time.perf_counter()
    hidden = cursor.hidden(model, ids)
    if sample.candidates:
        hidden = hidden[:, -1]
    z = logits(model, hidden).view(-1, model.config.vocab_size)
    elapsed = time.perf_counter() - start
    if not z.isfinite().all():
        raise FloatingPointError("nonfinite Bolt logits")
    target = torch.tensor(sample.targets)
    lp = F.log_softmax(z, dim=-1)
    pred = lp.argmax(-1)
    correct = pred == target
    if sample.candidates:
        choices = torch.tensor(sample.candidates)
        local = lp.index_select(1, choices)
        matched = choices[local.argmax(-1)] == target
        choice_lp = lp - torch.logsumexp(local, dim=1, keepdim=True)
        choice_nll = -choice_lp.gather(1, target[:, None]).sum().item()
    else:
        matched = correct
        choice_nll = None
    return lp, {
        "tokens": len(target),
        "correct": correct.sum().item(),
        "matched": matched.sum().item(),
        "answers": "".join(str(int(x)) for x in matched) if sample.candidates else "",
        "nll_sum": -lp.gather(1, target[:, None]).double().sum().item(),
        "choice_nll": choice_nll,
        "seconds": round(elapsed, 6),
        "decode_bytes": cursor.nbytes,
    }


def samples(data, tok, task, split, n, count, seed, tail):
    if task in ("paper", "support", "replacement"):
        from .papers import language, questions

        if task == "paper":
            return language(data, tok, split, n, count, tail)
        return questions(data, tok, split, n, count, seed, task == "replacement")
    if task == "pg":
        if split != "test":
            raise ValueError("PG-19 is reserved for replication")
        return tasks.pg(data, tok, n, count, tail)
    if task == "wiki":
        return tasks.wiki(data, tok, split, n, count, tail)
    if task == "squad":
        return tasks.squad(data, tok, split, n, count, seed)
    return tasks.records(
        data, tok, split, n, count, seed, overwrite=task == "overwrite"
    )


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    model, tok = load(args.data / BOLT)
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("duplicate method")
    n = args.length
    budget = int(3 * 2 * n * 512 * args.bits / 8)
    transform, svd = parameters(args, budget)
    order = np.random.default_rng(6427)
    fields = [
        "task",
        "split",
        "seed",
        "unit",
        "length",
        "obs",
        "method",
        "budget",
        "tokens",
        "correct",
        "matched",
        "answers",
        "nll_sum",
        "choice_nll",
        "kl_sum",
        "agree",
        "global_bytes",
        "prefix_bytes",
        "retained",
        "decode_bytes",
        "encode_products",
        "read_products",
        "ranks",
        "bitplanes",
        "prefill_s",
        "encode_s",
        "seconds",
    ]
    with args.out.open("x", newline="") as f:
        wr = csv.DictWriter(f, fields, lineterminator="\n")
        wr.writeheader()
        for task in args.tasks:
            count = args.skip + args.count if args.count else None
            dataset = samples(
                args.data, tok, task, args.split, n, count, args.seed, args.tail
            )
            for sample in islice(dataset, args.skip, None):
                start = time.perf_counter()
                dense, q = prefill(model, sample.prefix, args.obs)
                prefill_s = time.perf_counter() - start
                if dense.length != n:
                    raise ValueError("prefix length changed")
                methods = [m for m in args.methods if m != "dense"]
                for method in ["dense", *order.permutation(methods)]:
                    start = time.perf_counter()
                    prompt = compress_method(method, dense, q, budget, transform, svd)
                    encode_s = time.perf_counter() - start
                    if method != "dense" and prompt.global_kv.nbytes > budget:
                        raise ValueError("global cache budget exceeded")
                    ops = bolt_products(
                        method,
                        n,
                        args.obs,
                        len(sample.suffixes),
                        len(sample.suffixes[0]),
                        method in BASIS,
                        prompt.direct,
                    )
                    lp, result = measure(model, sample, prompt)
                    if method == "dense":
                        ref = lp
                    kl = (ref.exp() * (ref - lp)).double().sum().item()
                    agree = int((ref.argmax(-1) == lp.argmax(-1)).sum())
                    ranks = getattr(prompt.global_kv, "ranks", list)()
                    if method == "cobra":
                        ranks = [
                            x.basis.shape[1] for x in prompt.global_kv.rows.values()
                        ]
                    wr.writerow(
                        dict(
                            task=task,
                            split=args.split,
                            unit=sample.unit,
                            seed=args.seed,
                            length=n,
                            obs=args.obs,
                            method=method,
                            budget=budget,
                            kl_sum=kl,
                            encode_products=ops[0],
                            read_products=ops[1],
                            agree=agree,
                            global_bytes=prompt.global_kv.nbytes,
                            prefix_bytes=prompt.nbytes,
                            retained="/".join(
                                str(prompt.global_kv.length(i)) for i in q
                            ),
                            ranks="/".join(map(str, ranks)),
                            bitplanes="/".join(
                                str(int(row.precision.sum()))
                                for row in prompt.global_kv.rows.values()
                            )
                            if method in BASIS or method in ALTERNATE
                            else "",
                            prefill_s=round(prefill_s, 6),
                            encode_s=round(encode_s, 6),
                            **result,
                        )
                    )
                    f.flush()
                    print(
                        task,
                        sample.unit,
                        method,
                        result["matched"],
                        round(result["nll_sum"] / result["tokens"], 5),
                        round(kl / result["tokens"], 5),
                        round(encode_s, 2),
                        result["seconds"],
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=[
            "wiki",
            "records",
            "overwrite",
            "squad",
            "pg",
            "paper",
            "support",
            "replacement",
        ],
        required=True,
    )
    p.add_argument(
        "--split", choices=["train", "validation", "test"], default="validation"
    )
    p.add_argument("--count", type=int)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--bits", type=float, default=3.125)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--tail", type=int, default=64)
    p.add_argument("--obs", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1729)
    evaluate(p.parse_args())
