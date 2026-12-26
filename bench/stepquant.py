"""Fit the dual-axis mixed-width control on dense RWKV-7 training trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wigra import matrix
from wigra.rwkv import RWKV7

from .assets import RWKV
from .corpus import streams

WIDTHS = np.array([2, 4, 6, 8])


def assign(cost, total):
    """Minimum cost with an exact even sum of row widths, excluding pivots."""
    n = len(cost)
    extra = total - 2 * n
    if (
        cost.shape != (n, 4)
        or not 0 <= extra <= 6 * n
        or extra % 2
        or not np.isfinite(cost).all()
    ):
        raise ValueError("infeasible width assignment")
    k = extra // 2
    choices = np.zeros((n, k + 1), dtype=np.uint8)
    prev = np.full(k + 1, np.inf)
    prev[0] = 0
    for i, row in enumerate(cost):
        scores = prev + row[0]
        for j in range(1, min(k, 3) + 1):
            other = prev[:-j] + row[j]
            update = other < scores[j:]
            choices[i, j:][update] = j
            np.minimum(scores[j:], other, out=scores[j:])
        prev = scores
    widths = np.empty(n, np.uint8)
    for i in range(n - 1, -1, -1):
        j = int(choices[i, k])
        widths[i] = WIDTHS[j]
        k -= j
    if k or widths.sum() != total:
        raise ArithmeticError("width traceback failed")
    return widths


def half(x):
    return np.maximum(x, 2.0**-24).astype(np.float16).astype(np.float32)


def reconstruct(x, importance, widths):
    """Offline spatial fit. x has shape [examples, heads, keys, values]."""
    pivot = widths[..., None] == 16
    bits = np.where(pivot, 4, widths[..., None]).astype(np.int32)
    limit = ((1 << (bits - 1)) - 1).astype(np.float32)
    w = importance[..., None]
    row = half(np.sqrt(np.abs(x).mean(-1, keepdims=True) / w))
    step = row * (1 << (8 - bits)).astype(np.float32)
    y = np.where(pivot, 0, x / step)
    peak = (np.abs(y) / limit).max(-2, keepdims=True).clip(min=2.0**-24)
    code = np.rint(y / peak).clip(-limit, limit)
    weight = code * (w * step) ** 2
    den = (code * weight).sum(-2, keepdims=True)
    num = (y * weight).sum(-2, keepdims=True)
    col = half(np.divide(num, den, out=peak, where=den > 0))
    code = np.rint(y / col).clip(-limit, limit)
    return np.where(pivot, x.astype(np.float16).astype(np.float32), step * code * col)


def fit_layer(x, omega, retention, pivots=13):
    """Scale and precision choices for a single 32-head layer at 2304 B/head."""
    weights = np.log(omega.clip(min=1e-30)) * 0.125
    weights = np.exp(weights - weights.mean(-1, keepdims=True)).astype(np.float32)
    ell = retention.clip(max=-1e-15)
    lifetime = np.expm1(2048 * ell) / np.expm1(2 * ell)
    h, d = weights.shape
    bits = np.full((h, d), 4, dtype=np.uint8)

    def loss(code):
        diff = (x - code).astype(np.float64)
        return np.square(diff).mean(axis=(0, 3)) * lifetime

    risk = loss(reconstruct(x, weights, bits)) - loss(
        x.astype(np.float16).astype(np.float32)
    )
    pick = np.argsort(-risk.ravel(), kind="stable")[:pivots]
    bits.flat[pick] = 16
    integer = bits != 16
    costs = []
    for b in WIDTHS:
        bits[integer] = b
        costs.append(loss(reconstruct(x, weights, bits))[integer])
    bits[integer] = assign(np.stack(costs, axis=1), 4 * h * d - 16 * pivots)
    return weights, bits


class Samples:
    def __init__(self, layers):
        self.states = [[] for _ in range(layers)]
        self.retention = [0] * layers
        self.impact = [0] * layers
        self.count = [0] * layers

    def __call__(self, i, inputs, y, gate):
        q, k, v, decay, left, right = inputs
        self.retention[i] = self.retention[i] + decay.double().log().sum(0)
        z = decay * q + right * (q * left).sum(-1, keepdim=True)
        self.impact[i] = self.impact[i] + z.double().square().sum(0)
        self.count[i] += len(q)
        state = torch.zeros((*q.shape[1:], v.shape[-1]))
        for j in range(len(q)):
            projection = right[j, :, None] @ state
            state.mul_(decay[j, :, :, None])
            state.addcmul_(left[j, :, :, None], projection)
            state.addcmul_(k[j, :, :, None], v[j, :, None])
            if (j + 1) % 128 == 0:
                self.states[i].append(state.clone().numpy())

    def fit(self):
        layers = []
        for i, x in enumerate(self.states):
            layers.append(
                fit_layer(
                    np.stack(x),
                    self.impact[i].numpy() / self.count[i],
                    self.retention[i].numpy() / self.count[i],
                )
            )
        return (np.stack(z) for z in zip(*layers, strict=True))


@torch.inference_mode()
def fit(data, out, threads):
    torch.set_num_threads(threads)
    model = RWKV7(data / RWKV, lambda i: matrix(32, 64, 64, budget=524288))
    recorder = Samples(model.layers)
    model.observe = recorder
    for idx, ids in streams(data, "train", model.tokenizer.encode, 512, count=8):
        model.reset()
        model.hidden(ids)
        print("fitted trajectory", idx, flush=True)
    w, b = recorder.fit()
    if not np.all(b.sum((1, 2)) == 8192) or not np.isfinite(w).all():
        raise ArithmeticError("invalid precision map")
    with out.open("xb") as f:
        np.savez(f, impact=w, widths=b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    fit(args.data, args.out, args.threads)
