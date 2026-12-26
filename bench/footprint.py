"""Peak RSS and retained arrays in fresh Linux worker processes."""

import argparse
import csv
import gc
import multiprocessing
import weakref
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def snapshot():
    """Read Linux resident usage and its high-water mark together."""
    gc.collect()
    lines = Path("/proc/self/status").read_text().splitlines()
    rss = {
        s.split()[0]: int(s.split()[1]) * 1024
        for s in lines
        if s.startswith(("VmRSS:", "VmHWM:"))
    }
    return rss["VmRSS:"], rss["VmHWM:"]


def static_bytes(name, basis, svd, n):
    """Static numerical tables required to encode and read one configuration."""
    from .bolt_eval import BASIS

    if name == "cobra":
        return svd.nbytes + (
            sum((2 * (1 << b) - 1) * 4 for b in {b for _, b in svd.schedule.values()})
        )
    if name in BASIS:
        transforms = sum(
            t.nbytes for x in basis.values() for t in x.values() if hasattr(t, "nbytes")
        )
        # Signs, distortion gains, reconstruction levels and thresholds.
        return (
            transforms
            + 4 * n
            + 6 * 8
            + sum((2 * (1 << b) - 1) * 4 for b in range(1, 7))
        )

    if name.startswith(("center", "sink2", "sink3", "turbo")):
        b = 2 if "2" in name else 3
        return (2 * (1 << b) - 1) * 4 + 4 * (
            512**2 if name.startswith("turbo") else 512
        )
    if name in ("wigra", "fixed", "mixed", "energy", "mass"):
        return 4 * (512 + 7)
    return 0


def parameter_bytes(parameters):
    """Count logical tensors and distinct live CPU storage, including tied weights."""
    logical = 0
    unique = {}
    for x in parameters:
        logical += x.nbytes
        storage = x.untyped_storage()
        unique[storage.data_ptr()] = storage.nbytes()
    return logical, sum(unique.values())


def measure(args, name):
    import torch

    from .assets import BOLT, RWKV

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if args.mode == "bolt":
            from wigra.bolt import Cursor, load, logits, prefill

            from .bolt_eval import compress_method, parameters
            from .tasks import wiki

            args.methods = [name]
            budget = int(6 * args.length * 512 * args.bits / 8)
            model, tok = load(args.data / BOLT)
            basis, svd = parameters(args, budget)
            sample = next(wiki(args.data, tok, "train", args.length, 1, args.steps))
            weights, storage = parameter_bytes(model.parameters())
            ready, _ = snapshot()
            dense, probes = prefill(model, sample.prefix)
            _, pre = snapshot()
            refs = [weakref.ref(x) for x in dense.global_kv.pairs.values()]
            prefix = compress_method(name, dense, probes, budget, basis, svd)
            del dense, probes
            cursor = Cursor(prefix, args.steps)
            payload = prefix.global_kv.nbytes
            state = cursor.nbytes
            static = static_bytes(name, basis, svd, args.length)
            workspace = None
            carried, after = snapshot()
            if name != "dense" and any(ref() is not None for ref in refs):
                raise ArithmeticError("uncompressed prefix retained")
            for token in sample.suffixes[0]:
                pred = logits(model, cursor.hidden(model, [token]))
        else:
            from wigra.rwkv import RWKV7

            from .corpus import streams
            from .recurrent import calibration, factory

            stats, quotas = calibration(args.data, [name], True)
            model = RWKV7(
                args.data / RWKV,
                factory(name, args.budget, stats, quotas, compact=True),
            )
            del stats, quotas
            _, doc = streams(
                args.data, "train", model.tokenizer.encode, args.length + args.steps, 1
            )[0]
            weights, storage = parameter_bytes(model.weights.values())
            ready, _ = snapshot()
            model.hidden(doc[: args.length])
            _, pre = snapshot()
            payload = sum(x.state_bytes for x in model.memory)
            state = payload + model.shift.nbytes
            workspace = model.workspace_bytes
            static = sum(x.config_bytes for x in model.memory)
            carried, after = snapshot()
            for token in doc[args.length :]:
                pred = model.logits(model.hidden([token]))
        if not pred.isfinite().all():
            raise ArithmeticError("nonfinite output")
        end, high = snapshot()
        return {
            "model": args.mode,
            "method": name,
            "length": args.length,
            "steps": args.steps,
            "weight_arrays": weights,
            "weight_storage": storage,
            "payload": payload,
            "state": state,
            "workspace": workspace,
            "static": static,
            "ready_rss": ready,
            "prefill_peak": pre,
            "carried_rss": carried,
            "encoded_peak": after,
            "decoded_rss": end,
            "peak_rss": max(high, pre, after, ready, carried, end),
        }


def evaluate(args):
    if args.steps < 1:
        raise ValueError("expected at least one decode step")
    context = multiprocessing.get_context("spawn")
    with args.out.open("x", newline="") as out:
        writer = None
        for name in args.methods:
            with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
                row = executor.submit(measure, args, name).result()
            if writer is None:
                writer = csv.DictWriter(out, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(name, row["state"], row["peak_rss"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=["bolt", "rwkv"], required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--budget", type=int, default=2304)
    p.add_argument("--bits", type=float, default=3.125)
    p.add_argument("--threads", type=int, default=4)
    evaluate(p.parse_args())
