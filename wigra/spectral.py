"""An integer, post-RoPE implementation of the KV-COBRA rank/bit objective."""

from functools import lru_cache

import numpy as np
import torch
from scipy.fft import dct
from scipy.linalg import hadamard

from ._native import apply_codes, quantize
from .cache import PackedKV


def solve(weights, bytes_per_token, minimum=8):
    """Exact DP for the spectral surrogate on a byte-aligned rank grid.

    One bit width per matrix. Use the normalized high-rate proxy from
    arXiv:2609.24298, Eq. 8, enforcing b >= 2 even at smaller budgets.
    """
    h, d = weights.shape
    if d % 8 or minimum % 8 or minimum <= 0 or bytes_per_token < h * minimum // 4:
        raise ValueError("infeasible rank grid")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("invalid direction weights")
    n = min(h * (d // 8) * 6, bytes_per_token)
    prev = np.full(n + 1, -np.inf)
    prev[0] = 0
    move = np.zeros((h, n + 1, 2), np.int32)
    for j, row in enumerate(weights.cumsum(axis=1)):
        best = np.full_like(prev, -np.inf)
        for r in range(minimum, d + 1, 8):
            for b in range(2, 7):
                cost = r * b // 8
                if cost > n:
                    continue
                gain = row[r - 1] * (1.0 - 4.0 ** (-b) / 12)
                trial = prev[: n - cost + 1] + gain
                idx = trial > best[cost:]
                move[j, cost:][idx] = r, b
                np.maximum(best[cost:], trial, out=best[cost:])
        prev = best
    pos = int(prev.argmax())
    schedule = []
    for j in reversed(range(h)):
        r, b = map(int, move[j, pos])
        if not r:
            raise ArithmeticError("unreachable rank allocation")
        schedule.append((r, b))
        pos -= r * b // 8
    return schedule[::-1]


@lru_cache(maxsize=64)
def equalizer(r):
    # For non-power-of-two ranks, combine the largest power-of-two
    # Hadamard with an orthonormal DCT on the odd part.
    even = r & -r
    transform = hadamard(even) / np.sqrt(even)
    if r != even:
        transform = np.kron(dct(np.eye(r // even), norm="ortho"), transform)
    rng = np.random.default_rng(3187)
    transform *= rng.choice([-1.0, 1.0], size=(r, 1))
    return torch.from_numpy(transform.astype(np.float32))


@lru_cache(maxsize=5)
def levels(bits):
    # Uniform Gaussian scalar quantizer in row-RMS units, with symmetric
    # clipping. The interval is fixed independently of calibration data.
    half = 1 << (bits - 1)
    delta = {2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041}[bits]
    x = (torch.arange(2 * half, dtype=torch.float32) - half + 0.5) * delta
    return x, (x[:-1] + x[1:]) * 0.5


class RotatedSVD:
    def __init__(self, x, basis, bits):
        self.shape = x.shape
        self.basis = basis
        self.bits = bits
        self.mean = x.mean(0).half()
        z = (x - self.mean) @ basis
        rms = z.square().mean(1, keepdim=True).sqrt()
        self.rms = rms.half()
        scaled = z / rms.clamp_min(1e-15)
        self.codes = quantize(scaled.numpy(), levels(bits)[1].numpy(), bits)
        self.nbytes = self.codes.nbytes + self.rms.nbytes + self.mean.nbytes

    def decode(self):
        z = apply_codes(
            self.codes,
            levels(self.bits)[0].numpy(),
            self.rms.float().numpy(),
            self.bits,
            None,
            False,
        )
        return torch.from_numpy(z) @ self.basis.T + self.mean


class Profile:
    """A calibrated rank profile and transforms, shared across prompts."""

    def __init__(self, frames, length, budget, sinks=4):
        keys = list(frames)
        h = len(keys) // 2
        d = frames[keys[0]]["frame"].shape[0]
        n = length - sinks
        # Each side pays for its own exact leading rows, FP16 means
        # and one FP16 scale per compressed token.
        room = (budget // 2 - h * (2 * (sinks + 1) * d + 2 * n)) // n
        self.schedule = {}
        self.nbytes = 0
        self.sinks, self.length, self.budget = sinks, length, budget
        for side in (0, 1):
            source = [k for k in keys if k[1] == side]
            weights = np.stack([frames[k]["weight"].numpy() for k in source])
            for k, (r, b) in zip(source, solve(weights, room), strict=True):
                basis = frames[k]["frame"][:, :r] @ equalizer(r)
                self.schedule[k] = basis, b
                self.nbytes += basis.nbytes

    def encode(self, pairs):
        rows, first = {}, {}
        for i, pair in pairs.items():
            if pair.shape[1] != self.length:
                raise ValueError("wrong SVD profile length")
            first[i] = pair[:, : self.sinks].clone()
            for side, x in enumerate(pair[:, self.sinks :].float()):
                key = i, side
                rows[key] = RotatedSVD(x, *self.schedule[key])
        result = PackedKV(rows, first, leading=True)
        if result.nbytes > self.budget:
            raise ArithmeticError("SVD payload exceeds budget")
        return result
