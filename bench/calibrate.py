"""Estimate read sensitivity on training data without storing token traces."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wigra import matrix
from wigra.rwkv import RWKV7

from .corpus import streams


class Sensitivity:
    """Diagonal discounted observability Gramian on actual training trajectories."""

    def __init__(self, model, horizon=16, discount=0.9):
        self.model = model
        self.horizon = horizon
        self.discount = discount
        self.gram = torch.zeros((model.layers, model.h, model.d), dtype=torch.float64)
        self.power = torch.zeros_like(self.gram)
        self.readouts = torch.zeros(
            (model.layers, model.h, model.d, model.d), dtype=torch.float64
        )

    def __call__(self, i, args, y, gate):
        q, _, _, decay, left, right = args
        m = self.model
        prefix = f"model.layers.{i}.linear_attn."
        gain = m.weights[prefix + "g_norm.weight"].float()
        norm = m.weights[prefix + "o_proj.weight"].float().square().sum(0)
        # Approximate the downstream squared gain, ignoring off-diagonal
        # terms and the two directions suppressed by GroupNorm.
        response = (gate.square() * (gain.square() * norm).view(m.h, m.d)).mean(-1)
        scale = response / (y.var(-1, correction=0) + m.config["group_norm_epsilon"])
        channels = y.double().transpose(0, 1)
        self.readouts[i] += channels.mT @ channels
        z = q
        for j in range(self.horizon):
            # z is a future query pulled back through the intervening
            # transitions on this calibration sequence only.
            z = z[1:]
            z = decay[1 : len(z) + 1] * z + right[1 : len(z) + 1] * (
                left[1 : len(z) + 1] * z
            ).sum(-1, keepdim=True)
            moment = z.square() * self.discount**j
            self.power[i] += moment.sum(0)
            self.gram[i] += (moment * scale[j + 1 :, :, None]).sum(0)

    def metrics(self):
        def smooth(x):
            a = x / x.mean((1, 2), keepdim=True).clamp_min(1e-20)
            return (a * 0.95 + 0.05).float().numpy()

        def frame(covariance):
            return (
                torch.linalg.eigh(covariance).eigenvectors.mT.flip(-2).float().numpy()
            )

        groups = self.readouts.view(-1, 3, *self.readouts.shape[1:]).sum(1)
        return {
            "full": smooth(self.gram),
            "query": smooth(self.power),
            "heads": frame(self.readouts),
            "shared": frame(groups),
        }


def fit_rwkv(data, model, out):
    estimator = Sensitivity(model)
    model.observe = estimator
    documents = streams(data, "train", model.tokenizer.encode, 512, count=8)
    for idx, ids in documents:
        model.reset()
        model.hidden(ids)
        print("calibrated", idx, flush=True)
    model.observe = None
    np.savez(out, **estimator.metrics())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = RWKV7(
        args.data / "RWKV7-G1n-1.5B-20261212",
        lambda _: matrix(32, 64, 64, budget=524288),
    )
    fit_rwkv(args.data, model, args.out)
