"""Collect dense RWKV-7 row energy on the eight calibration passages."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wigra import matrix
from wigra.rwkv import RWKV7
from wigra_affine import row_energy

from .assets import RWKV
from .corpus import streams


def fit(data, destination):
    model = RWKV7(
        data / RWKV,
        lambda _: matrix(32, 64, 64, budget=32 * 64 * 64 * 4, bits=32),
    )
    power = np.zeros((model.layers, model.h, model.d), dtype=np.float64)

    def observe(i, inputs, y, gate):
        power[i] += row_energy(*inputs[1:])

    model.observe = observe
    for index, ids in streams(data, "train", model.tokenizer.encode, 512, count=8):
        model.reset()
        model.hidden(ids)
        print("calibrated", index, flush=True)
    with destination.open("xb") as out:
        np.savez(out, power=power)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.data, args.out)
