"""Matched global-prefix caches on a frozen Nemotron 3.5 Bolt text tower."""

import argparse
import csv
from collections import UserDict
from contextlib import ExitStack
from pathlib import Path

import torch

from bench import population
from bench.assets import BOLT
from bench.bolt_eval import compress_method
from bench.corrections import make
from bench.forecast_audit import LIMIT, Diagnostic
from bench.forecast_audit import POLICIES as FIELDS
from bench.retention import Teacher, Writer
from bench.retention_stats import Plan
from wigra.bolt import SOURCES, Cursor, Prefix, load, logits
from wigra_pairs import PairPlan, capture
from wigra_trellis.attention import gains, project
from wigra_trellis.balance import balance
from wigra_trellis.seal import seal

PREVIOUS = (
    "kivi32",
    "kivi64",
    "turbo3sink",
    "guarded",
    "guardrate",
    "shapequota",
    "seal",
    "pairs",
    "pairs3",
)
PLAIN = {"frozen": "static", "prior": "prior", "unscaled": "causal"}
BALANCED = {
    "balanced": "causal",
    "locked": "locked",
    "prior_bal": "prior",
    "pooled": "pooled",
    "constant": "constant",
}
METHODS = ("dense", *PREVIOUS, *PLAIN, *BALANCED)
REPLICATION = ("dense", "prior_bal", "balanced")
REPLICATE = {"text": 16, "records": 16}
PLAN = Plan(
    "bolt",
    "balanced",
    PREVIOUS,
    ("frozen", "locked"),
    ("prior", "unscaled", "prior_bal", "pooled", "constant"),
)


class Encoders:
    """Prompt-independent plans and transforms shared across the evaluation set."""

    def __init__(self, data, n, methods=METHODS):
        active = set(methods)
        if n not in (1024, 2048) or not active or not active.issubset(METHODS):
            raise ValueError("unsupported cache configuration")

        def source(name):
            return torch.load(data / name, map_location="cpu", weights_only=True)

        self.frame = self.fit = None
        if active & {"guarded", "guardrate", "shapequota"}:
            self.frame = source("transform.pt")
            if active & {"guarded", "guardrate"}:
                for key, value in source("response.pt").items():
                    self.frame[key]["response"] = value
        directional = active.intersection(PLAIN) or active.intersection(BALANCED)
        if directional:
            self.fit = source("empirical.pt")
        self.n = n
        self.limits = {"budget": n * 1200, "max_products": 16 * n * 512**2}
        books = source("pairs.pt") if active & {"pairs", "pairs3"} else None
        size = n // 1024
        self.plan = {}
        if "pairs" in active:
            self.plan["pairs"] = PairPlan(
                books,
                n,
                group=64,
                key_bits=2.05,
                sinks=32 * size,
                recent=40 * size,
                **self.limits,
            )
        if "pairs3" in active:
            self.plan["pairs3"] = PairPlan(
                books,
                n,
                group=16,
                key_bits=3.0,
                sinks=4 * size,
                recent=4 * size,
                **self.limits,
            )
        if directional:
            gains(n)

    def observations(self, name):
        if name == "shapequota":
            return 14 if self.n == 1024 else 15
        return 16 if name == "guarded" else 0

    def _legacy_cost(self, name):
        n, d = self.n, 512
        fields = 2 * len(SOURCES)
        if name in ("kivi32", "kivi64"):
            return 8 * fields * n * d, 4 * fields * n * d
        if name not in ("turbo3sink", "guarded", "guardrate", "shapequota"):
            raise ValueError("unknown legacy scheme")
        observed = 56 * self.observations(name)
        refined = name == "shapequota"
        work = 96 if refined else 32
        project = fields * n * d * d
        observe = observed * (
            (5 if refined else 4) * n * d + d * d + 24 * n + 16 * d + 128
        )
        return project + work * fields * n * d + observe, project + 8 * fields * n * d

    @torch.inference_mode()
    def encode(self, name, model, dense, q, keys):
        if dense.length != self.n:
            raise ValueError("unexpected length")
        if name == "dense":
            return dense, 0, 0
        pairs = dense.global_kv.pairs
        short = {i: v[-8:] for i, v in q.items()}
        if name in self.plan:
            plan = self.plan[name]
            cache = plan.encode(model, pairs, keys)
            products, read = plan.products, plan.read_products
        elif name in (
            "guarded",
            "guardrate",
            "kivi32",
            "kivi64",
            "turbo3sink",
            "shapequota",
        ):
            tail = self.observations(name)
            if tail and (
                any(len(v) < tail for v in q.values())
                or sum(v.size(1) for v in q.values()) != 56
            ):
                raise ValueError("unexpected query window")
            probes = {i: v[-tail:] for i, v in q.items()} if tail else q
            legacy = compress_method(
                name, dense, probes, self.limits["budget"], self.frame
            )
            cache = legacy.global_kv
            products, read = self._legacy_cost(name)
        else:
            if name == "seal":
                cache = seal(pairs, **self.limits)
            elif name in PLAIN:
                cache = project(
                    pairs,
                    short,
                    self.fit,
                    policy=PLAIN[name],
                    reserve=0.9,
                    **self.limits,
                )
            elif name in BALANCED:
                cache = balance(
                    pairs, short, self.fit, policy=BALANCED[name], **self.limits
                )
            else:
                raise ValueError("unknown cache method")
            products, read = cache.work.products, cache.work.read_products
            limit = 15 * self.n * 512**2
            if max(cache.work.transitions, cache.work.comparisons) > limit:
                raise ArithmeticError("trellis path budget exceeded")
        if (
            not 0 < cache.nbytes <= self.limits["budget"]
            or not 0 < products <= self.limits["max_products"]
            or not 0 < read <= 7 * self.n * 512**2
            or any(cache.length(i) != self.n for i in SOURCES)
        ):
            raise ArithmeticError("cache outside evaluation limits")
        return Prefix(self.n, dense.local, cache), products, read


class Continuation:
    """Reuse a suffix's exact sliding-only layers in a paired quality run.

    Each call evaluates a complete suffix once. No cursor is reused. The
    stock path is available to verify all logits and for timing.
    """

    def __init__(self, model, dense, suffixes):
        self.model = model
        self.local = dense.local
        self.length = dense.length
        self.ids = suffixes
        self.depth = SOURCES[0]
        self.count, self.steps = len(suffixes), len(suffixes[0])
        self.first = None

    def cursor(self, prompt):
        if (
            prompt.local is not self.local
            or prompt.length != self.length
            or prompt.direct
        ):
            raise ValueError(
                "expected identical local states and a reconstructed cache"
            )
        return Cursor(prompt, self.steps, self.count)

    @torch.inference_mode()
    def prepare(self, dense):
        cursor = self.cursor(dense)
        opts = cursor.inputs(self.model, self.ids)
        body = self.model.model
        x = body.embed_tokens(opts["input_ids"])
        self.inputs = None
        if body.hidden_size_per_layer_input:
            raw = body.get_per_layer_inputs(opts["input_ids"], x)
            self.inputs = body.project_per_layer_inputs(x, raw)
        self.mask = opts["attention_mask"]
        self.position = opts["position_ids"]
        self.embeddings = {
            k: body.rotary_emb(x, self.position, k) for k in body.unique_layer_types
        }
        if not all(layer.self_attn.is_sliding for layer in body.layers[: self.depth]):
            raise ValueError("prefix-dependent layer in shared block")
        self.first = self._run(cursor, x, 0, self.depth)

    def _run(self, cursor, x, start, end):
        body = self.model.model
        kv = UserDict()
        for i in range(start, end):
            kind = body.config.layer_types[i]
            side = self.inputs[:, :, i, :] if self.inputs is not None else None
            x = body.layers[i](
                x,
                side,
                shared_kv_states=kv,
                position_embeddings=self.embeddings[kind],
                attention_mask=self.mask[kind],
                position_ids=self.position,
                past_key_values=cursor,
                wigra_cache=None,
            )
        if end == self.depth and kv:
            raise ValueError("unexpected shared state dependency")
        return x

    @torch.inference_mode()
    def evaluate(self, prompt, *, stock=False, trace=None):
        cursor = self.cursor(prompt)
        if stock:
            hidden = (
                cursor.hidden(self.model, self.ids)
                if trace is None
                else trace.dense(cursor, self.model, self.ids)
            )
        else:
            body = self.model.model
            hidden = self._run(
                cursor, self.first.clone(), self.depth, body.config.num_hidden_layers
            )
            hidden = body.norm(hidden)
        if self.count > 1:
            hidden = hidden[:, -1]
        return logits(self.model, hidden).flatten(
            0, -2
        ), cursor.nbytes - prompt.global_kv.nbytes


class AllocationLog:
    """Fieldwise rank, precision, movement and token gain summaries."""

    def __init__(self, stream):
        self.stream = stream
        self.writer = None

    def record(self, index, unit, method, cache):
        for (source, part), row in cache.rows.items():
            if hasattr(row, "widths"):
                levels = torch.as_tensor(row.widths)
                gains = torch.as_tensor(row.gain)
            else:
                levels = row.precision
                gains = getattr(row, "scale", None)
            count = torch.bincount(levels.long(), minlength=7)
            if len(count) != 7 or levels.shape != (512,):
                raise ArithmeticError("invalid widths")
            token = torch.ones(1) if gains is None else gains.double()
            entry = {
                "index": index,
                "unit": unit,
                "method": method,
                "layer": source,
                "part": ("key", "value")[part],
                "rank": int((levels != 0).sum()),
                "planes": int(levels.sum()),
                **{f"width{b}": int(count[b]) for b in range(7)},
                "gain_min": float(token.min()),
                "gain_max": float(token.max()),
                "gain_deviation": float((token - 1.0).abs().mean()),
            }
            if self.writer is None:
                self.writer = csv.DictWriter(
                    self.stream, fieldnames=list(entry), lineterminator="\n"
                )
                self.writer.writeheader()
            self.writer.writerow(entry)
        self.stream.flush()


def independent(encoders, dense, q, name):
    from bench.balance_replica import Packet

    if name == "dense":
        return dense, 0, 0
    packet = Packet(
        dense.global_kv.pairs,
        q,
        encoders.fit,
        gains(dense.length).numpy(),
        live=name == "balanced",
    )
    return Prefix(dense.length, dense.local, packet), 0, 0


@torch.inference_mode()
def measure(
    model,
    encoders,
    writer,
    index,
    trial,
    *,
    stock=False,
    verify=False,
    replica=False,
    allocation=None,
    audit=None,
):
    if trial.candidates:
        if (
            len(trial.prefix) != 2048
            or len(trial.suffixes) != 8
            or any(len(s) != 32 for s in trial.suffixes)
        ):
            raise ValueError("unexpected correction dimensions")
    elif (
        len(trial.prefix) != 1024
        or len(trial.suffixes) != 1
        or len(trial.suffixes[0]) != 64
        or trial.suffixes[0][1:] != trial.targets[:-1]
    ):
        raise ValueError("misaligned text targets")
    dense, q, keys = capture(model, trial.prefix, 16)
    stock = stock or replica
    cont = Continuation(model, dense, trial.suffixes)
    if not stock or verify:
        cont.prepare(dense)
    if audit is not None:
        if replica or not 0 <= index < LIMIT:
            raise ValueError("audit outside the designated native subset")
        audit.start()
    teacher = Teacher(trial)
    for name in REPLICATION if replica else METHODS:
        if replica:
            cache, charge, read = independent(encoders, dense, q, name)
        else:
            cache, charge, read = encoders.encode(name, model, dense, q, keys)
        trace = audit if name == "dense" else None
        z, common = cont.evaluate(cache, stock=stock, trace=trace)
        if verify or (not stock and name == "dense"):
            check, size = cont.evaluate(cache, stock=not stock, trace=trace)
            if not torch.equal(z, check) or common != size:
                raise ArithmeticError("layer reuse changed model output")
            del check
        scores = teacher.evaluate((z,), dense=name == "dense")
        glob = cache.global_kv
        if audit is not None and name in FIELDS:
            audit.packets[name] = glob
        paths = getattr(glob, "work", None)
        if allocation is not None and (name in PLAIN or name in BALANCED):
            allocation.record(index, trial.unit, name, glob)
        writer.add(
            index,
            trial.unit,
            name,
            glob.nbytes,
            common,
            charge,
            scores,
            read=read,
            transitions=getattr(paths, "transitions", 0),
            comparisons=getattr(paths, "comparisons", 0),
        )
        del z, cache, glob
    if audit is not None:
        audit.finish(index, trial.unit, dense.global_kv.pairs, q, encoders.fit)


def run(data, task, start, stop, out, **options):
    counts = REPLICATE if options.get("replica") else population.SIZES
    if not 0 <= start < stop <= counts[task]:
        raise ValueError("invalid sample range")
    arrays = population.load(data, data / "population.npz")
    model, tok = load(data / BOLT)
    encoders = Encoders(data, 1024 if task == "text" else 2048)
    with ExitStack() as files:

        def create(path):
            return files.enter_context(path.open("x", newline=""))

        f = create(out)
        allocation = AllocationLog(create(out.with_suffix(".allocation.csv")))
        audit = None
        if not options.get("replica") and start < LIMIT:
            audit = Diagnostic(create(out.with_suffix(".forecasts.csv")))
        writer = Writer(f, "bolt", task)
        for i in range(start, stop):
            trial = make(arrays, "bolt", tok, task, i)
            measure(
                model,
                encoders,
                writer,
                i,
                trial,
                allocation=allocation,
                audit=audit if i < LIMIT else None,
                **options,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("task", choices=tuple(population.SIZES))
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    counts = REPLICATE if args.replica else population.SIZES
    stop = counts[args.task] if args.stop is None else args.stop
    run(
        args.data,
        args.task,
        args.start,
        stop,
        args.out,
        stock=args.stock,
        replica=args.replica,
        verify=args.verify,
    )
