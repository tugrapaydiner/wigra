"""Multi-query recall on the actual RWKV-7 checkpoint."""

import argparse
import csv
import string
from pathlib import Path

import numpy as np
import torch

from wigra.rwkv import RWKV7

from .assets import RWKV
from .corpus import streams
from .recurrent import calibration, factory
from .tasks import _insert

# Each name and each possible answer occupies one token following a space.
NAMES = (
    "Anna John Jack Tom Dave Robert Tim Paul Mary Jane Ann Kate Steve Sue Max James "
    "Ben Sarah Bob William Alex Daniel Catherine Mike Luke Dan Sam David Tony Lucy Lee "
    "Mark Peter Susan Michael Harry Nick Roger Walter Frank Andrew Adam Eric Nancy Clara "
    "Emily Bill Rick Emma Matt Brian Taylor Rose Tyler Helen Andy Scott Jim Ryan Maria "
    "Alice Alan George Laura Edward Martin Linda Jordan Richard Chris Monica Rachel Julia "
    "Charles Thomas Patricia Steven Jose Aaron Ashley Grace Victor Joy Fred Joan Nina Joe"
)


def ledger(encode, background, unit, seed, length, overwrite):
    """Sixteen keys, eight distinct probes, independent labels with replacement."""
    rng = np.random.default_rng([seed, unit, 1265])
    keys = rng.choice(NAMES.split(), 16, replace=False)
    labels = rng.integers(26, size=16)
    selected = rng.choice(16, 8, replace=False)
    alphabet = string.ascii_uppercase
    answers = [encode(" " + x) for x in alphabet]
    if any(len(ids) != 1 for ids in answers) or any(
        len(encode(" " + s)) != 1 for s in keys
    ):
        raise ValueError("unexpected ledger tokenization")
    before = [0] + encode(
        "Keep the last code for each name. Later entries replace earlier ones.\n"
    )

    def entry(i):
        return encode(f"\nThe code for {keys[i]} is")

    def complete(i, value):
        return entry(i) + answers[value] + encode(".\n")

    final = [complete(i, v) for i, v in enumerate(labels)]
    parts = final
    if overwrite:
        parts = [
            complete(i, (v + rng.integers(1, 26)) % 26) for i, v in enumerate(labels)
        ] + final
    ids = before + _insert(background, parts, length - len(before), rng, guard=96)
    ids.extend(encode("\nHere are the final codes.\n"))
    positions = []
    for idx in selected:
        ids.extend(entry(idx))
        positions.append(len(ids) - 1)
        # Earlier probes are completed with their correct independent
        # labels. The same key is never probed twice.
        ids.extend(answers[labels[idx]] + encode(".\n"))
    return (
        ids[: positions[-1] + 1],
        positions,
        [x[0] for x in answers],
        labels[selected].tolist(),
    )


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    stats, quotas = calibration(args.data, args.methods, True)
    model = RWKV7(args.data / RWKV, factory("dense", 0, None))
    encode = model.tokenizer.encode
    docs = streams(args.data, args.split, encode, args.length + 1, args.count)
    order = np.random.default_rng(276)
    with args.out.open("x", newline="") as out:
        writer = None
        for unit, background in docs:
            for task in ("records", "overwrite"):
                ids, pos, choices, target = ledger(
                    encode,
                    background[1:],
                    unit,
                    args.seed,
                    args.length,
                    task == "overwrite",
                )
                for name in order.permutation(args.methods):
                    model.set_memory(
                        factory(name, args.budget, stats, quotas, compact=True)
                    )
                    z = model.logits(model.hidden(ids)[pos])
                    if not z.isfinite().all():
                        raise FloatingPointError("nonfinite ledger logits")
                    p = z[:, choices].log_softmax(-1)
                    gold = torch.tensor(target)
                    hit = p.argmax(-1) == gold
                    correct = z.argmax(-1) == torch.tensor(choices)[gold]
                    state = sum(m.state_bytes for m in model.memory)
                    if name != "dense" and state > args.budget * model.layers * model.h:
                        raise ArithmeticError("state budget exceeded")
                    row = {
                        "split": args.split,
                        "article": unit,
                        "task": task,
                        "seed": args.seed,
                        "length": args.length,
                        "total": len(ids),
                        "method": name,
                        "budget": args.budget,
                        "tokens": len(target),
                        "matched": int(hit.sum()),
                        "correct": int(correct.sum()),
                        "answers": "".join(str(int(x)) for x in hit),
                        "choice_nll": float(
                            -p[torch.arange(len(gold)), gold].double().sum()
                        ),
                        "state": state,
                        "shifts": model.shift.nbytes,
                    }
                    if writer is None:
                        writer = csv.DictWriter(out, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    print(
                        unit,
                        task,
                        name,
                        int(hit.sum()),
                        round(row["choice_nll"], 3),
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=2304)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int, default=58341)
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="validation"
    )
    evaluate(parser.parse_args())
