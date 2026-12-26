"""Fit and evaluate a causal modulation of diagonal read sensitivity."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from wigra import matrix
from wigra.rwkv import RWKV7

from .assets import RWKV
from .corpus import books, streams

HORIZON = 16


def gain(model):
    weights = []
    for i in range(model.layers):
        prefix = f"model.layers.{i}.linear_attn."
        g = model.weights[prefix + "g_norm.weight"].float()
        norm = model.weights[prefix + "o_proj.weight"].float().square().sum(0)
        weights.append((g.square() * norm).view(model.h, model.d))
    return torch.stack(weights)


def examples(inputs, y, gate, weight, epsilon):
    q, k, v, decay, left, right = inputs
    response = (gate.square() * weight).mean(-1)
    variance = y.var(-1, correction=0) + epsilon
    # All seven features are defined at the current token.
    features = (
        torch.stack(
            (
                q.square().mean(-1),
                k.square().mean(-1),
                v.square().mean(-1),
                (1 - decay).mean(-1),
                left.square().mean(-1),
                response,
                variance,
            ),
            -1,
        )
        .clamp_min(1e-15)
        .log()
    )
    # Labels are only constructed offline. Do not treat the last positions
    # as low-loss examples just because future observations are missing.
    size = len(q) - HORIZON
    if size <= 0:
        raise ValueError("sequence shorter than forecast horizon")
    target = torch.zeros_like(response[:size])
    scale = response / variance
    z = q
    for j in range(HORIZON):
        z = z[1:]
        t = slice(1, len(z) + 1)
        z = decay[t] * z + right[t] * (left[t] * z).sum(-1, keepdim=True)
        target += 0.9**j * z[:size].square().mean(-1) * scale[j + 1 : j + 1 + size]
    return torch.cat((features[:size], target.clamp_min(1e-30).log()[..., None]), -1)


def fit(records, ridge=0.1):
    """Separate regularized log-linear fits by layer and head."""
    x = records[..., :7].astype(np.float64)
    y = records[..., 7].astype(np.float64)
    center = x.mean(2, keepdims=True)
    scale = x.std(2, keepdims=True).clip(min=1e-3)
    z = (x - center) / scale
    location = y.mean(2)
    gram = z.swapaxes(2, 3) @ z + ridge * z.shape[2] * np.eye(7)
    rhs = z.swapaxes(2, 3) @ (y - location[:, :, None])[..., None]
    slope = np.linalg.solve(gram, rhs).squeeze(-1) / scale.squeeze(2)
    intercept = -(slope * center.squeeze(2)).sum(-1, keepdims=True)
    return np.concatenate((slope, intercept), axis=-1).astype("f"), location


def assess(records, coef, baseline):
    x = records[..., :7].astype(np.float64)
    y = records[..., 7] - baseline[:, :, None]
    pred = (x * coef[:, :, None, :7]).sum(-1) + coef[:, :, 7, None]
    pred = np.clip(pred, -2, 2)
    return {
        "count": y.size,
        "fixed_sse": float((y**2).sum()),
        "causal_sse": float(((y - pred) ** 2).sum()),
        "cross": float((pred * y).sum()),
        "prediction_ss": float((pred**2).sum()),
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    model = RWKV7(args.data / RWKV, lambda _: matrix(32, 64, 64, budget=524288))
    read_gain = gain(model)
    eps = model.config["group_norm_epsilon"]
    if args.split == "pg":
        docs = books(args.data, model.tokenizer.encode, 512, args.count)
    else:
        docs = streams(
            args.data,
            args.split,
            model.tokenizer.encode,
            512,
            8 if args.split == "train" else args.count,
        )
    examples_per_layer = []

    def collect(i, inputs, y, gate):
        examples_per_layer.append(examples(inputs, y, gate, read_gain[i], eps))

    model.observe = collect
    samples, output = [], []
    if args.split != "train":
        params = dict(np.load(args.data / "forecast.npz"))
    for idx, ids in docs:
        examples_per_layer.clear()
        model.reset()
        model.hidden(ids)
        records = torch.stack(examples_per_layer).transpose(1, 2).numpy()
        if args.split == "train":
            samples.append(records)
        else:
            score = assess(records, params["coef"], params["location"])
            output.append({"split": args.split, "article": idx, **score})
        print(args.split, idx, flush=True)
    if args.split == "train":
        coef, location = fit(np.concatenate(samples, axis=2))
        with args.out.open("xb") as out:
            np.savez(out, coef=coef, location=location, gain=read_gain.numpy(), eps=eps)
    else:
        with args.out.open("x", newline="") as out:
            writer = csv.DictWriter(out, list(output[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation", "test", "pg"], default="train"
    )
    parser.add_argument("--count", type=int)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
