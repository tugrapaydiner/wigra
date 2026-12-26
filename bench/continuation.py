"""Compare teacher-forced block and single-token execution on identical inputs."""

import argparse
import copy
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from . import corpus, tasks
from .assets import BOLT, RWKV


class Transposed:
    """Full value-by-key PyTorch recurrence, independent of the native kernels."""

    def __init__(self):
        self.state = torch.zeros(32, 64, 64)

    def reset(self):
        self.state.zero_()

    def affine(self, *arrays):
        outputs = []
        for q, k, v, w, b, a in zip(*map(torch.from_numpy, arrays), strict=True):
            previous = self.state
            self.state = (
                previous * w[:, None, :]
                + (previous @ a[:, :, None]) @ b[:, None, :]
                + v[:, :, None] @ k[:, None, :]
            )
            outputs.append((self.state @ q[:, :, None]).squeeze(-1))
        return torch.stack(outputs).numpy()


def recurrent(args):
    from wigra.rwkv import RWKV7

    from .recurrent import calibration, factory

    model = RWKV7(args.data / RWKV, factory("dense", 0, None))
    table, quotas = calibration(args.data, args.methods, True)
    encode = model.tokenizer.encode
    size = args.length + 1
    if args.split == "pg":
        docs = corpus.books(args.data, encode, size, args.count)
    else:
        docs = corpus.streams(args.data, args.split, encode, size, args.count)
    for unit, ids in docs:
        x, gold = ids[:-1], torch.tensor(ids[1:])
        n = args.steps
        for name in args.methods:
            cell = (
                (lambda _: Transposed())
                if name == "torch"
                else factory(name, 2304, table, quotas, compact=True)
            )
            model.set_memory(cell)
            hidden = model.hidden(x)
            batch = torch.cat([model.logits(h) for h in hidden.split(128)])
            model.reset()
            model.hidden(x[:-n])
            single = torch.cat([model.logits(model.hidden([i])) for i in x[-n:]])
            yield unit, name, gold, batch, single, slice(-n, None)


def stock(model, sample, n):
    """Execute both layouts through Transformers' own SDPA and cache code."""
    configs = [
        layer.self_attn.config
        for layer in model.model.layers
        if not layer.self_attn.is_sliding
    ]
    saved = [config._attn_implementation for config in configs]
    prompt, ids = torch.tensor([sample.prefix]), torch.tensor(sample.suffixes)
    try:
        for config in configs:
            config._attn_implementation = "sdpa"
        cache = model.model(input_ids=prompt, use_cache=True).past_key_values
        batch = model(
            input_ids=ids, past_key_values=copy.deepcopy(cache), use_cache=True
        )
        outputs = []
        for j in range(n):
            out = model(
                input_ids=ids[:, j : j + 1], past_key_values=cache, use_cache=True
            )
            cache = out.past_key_values
            outputs.append(out.logits[0])
        return batch.logits[0].float(), torch.cat(outputs).float()
    finally:
        for config, value in zip(configs, saved, strict=True):
            config._attn_implementation = value


def attention(args):
    from wigra.bolt import Cursor, load, logits, prefill

    from .bolt_eval import compress_method, parameters

    model, tok = load(args.data / BOLT)
    budget = int(6 * args.length * 512 * 3.125 / 8)
    transform, svd = parameters(args, budget)
    n = args.steps
    if args.split == "pg":
        docs = tasks.pg(args.data, tok, args.length, args.count, 64)
    else:
        docs = tasks.wiki(args.data, tok, args.split, args.length, args.count, 64)
    for sample in docs:
        dense, q = prefill(model, sample.prefix, 16)
        ids = sample.suffixes[0]
        for name in args.methods:
            if name == "stock":
                batch, single = stock(model, sample, n)
            else:
                prefix = compress_method(name, dense, q, budget, transform, svd)
                if name != "dense" and prefix.global_kv.nbytes > budget:
                    raise ArithmeticError("global cache budget exceeded")
                full = Cursor(prefix, limit=len(ids))
                batch = logits(model, full.hidden(model, ids))[0]
                cursor = Cursor(prefix, limit=n)
                single = torch.cat(
                    [logits(model, cursor.hidden(model, [i]))[0] for i in ids[:n]]
                )
            yield (
                sample.unit,
                name,
                torch.tensor(sample.targets),
                batch,
                single,
                slice(n),
            )


def divergence(p, q):
    a, b = p.double().log_softmax(-1), q.double().log_softmax(-1)
    return max(0.0, float((a.exp() * (a - b)).sum()))


def agreement(a, b):
    return int((a.argmax(-1) == b.argmax(-1)).sum())


def encode_scores(batch, single, gold, part, dense):
    if not (batch.isfinite().all() and single.isfinite().all()):
        raise ArithmeticError("nonfinite logits")
    total = F.cross_entropy(batch, gold, reduction="none").double()
    block = batch[part]
    d_block, d_single = dense
    return {
        "full_nll": float(total.sum()),
        "full_correct": int((batch.argmax(-1) == gold).sum()),
        "block_nll": float(total[part].sum()),
        "single_nll": float(
            F.cross_entropy(single, gold[part], reduction="none").double().sum()
        ),
        "block_kl": divergence(d_block, block),
        "single_kl": divergence(d_single, single),
        "layout_kl": divergence(block, single),
        "block_agree": agreement(d_block, block),
        "single_agree": agreement(d_single, single),
        "layout_agree": agreement(block, single),
        "block_max": float((d_block - block).abs().max()),
        "single_max": float((d_single - single).abs().max()),
    }


@torch.inference_mode()
def evaluate(args):
    if not (
        0 < args.steps <= min(64, args.length - 1)
        and args.methods[0] == "dense"
        and len(set(args.methods)) == len(args.methods)
    ):
        raise ValueError("use distinct methods starting with dense and a valid tail")
    torch.set_num_threads(args.threads)
    run = attention if args.mode == "bolt" else recurrent
    with args.out.open("x", newline="") as f:
        writer = None
        for unit, name, gold, batch, single, part in run(args):
            if name == "dense":
                dense = batch[part].clone(), single
            row = {
                "split": args.split,
                "unit": unit,
                "mode": args.mode,
                "method": name,
                "length": args.length,
                "steps": args.steps,
                **encode_scores(batch, single, gold, part, dense),
            }
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(unit, name, row["block_max"], row["single_max"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=["rwkv", "bolt"], required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--split", choices=["validation", "pg"], default="pg")
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--methods", nargs="+", required=True)
    evaluate(parser.parse_args())
