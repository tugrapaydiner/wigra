"""Independent FP64 implementation of the Bolt direction policies.

This numerical reference shares the calibration tables and random sign seed
but uses a dense Sylvester matrix, a heap, direct softmax Jacobian norms,
positive-half quantizer integration, and NumPy packing. Its temporary dense
products are outside the operational compute envelope.
"""

import heapq
import math
from functools import lru_cache

import numpy as np
import torch
from scipy.linalg import hadamard
from scipy.special import beta, betainc, ndtri, softmax


@lru_cache(maxsize=16)
def levels(n, bits):
    size = 1 << bits
    a = (n - 1) / 2
    z = ndtri(0.5 + (np.arange(size // 2) + 0.5) / size) / np.sqrt(n)
    for _ in range(1024):
        cuts = np.r_[0, (z[1:] + z[:-1]) / 2, 1]
        p = 0.5 * np.diff(betainc(0.5, a, cuts**2))
        first = -np.diff((1 - cuts**2) ** a) / (2 * a * beta(a, 0.5))
        target = first / p
        error = max(abs(z - target))
        z = target
        if error < 1e-11:
            break
    codebook = np.r_[-z[::-1], z]
    distortion = 1 + 2 * n * np.sum(p * z * z - 2 * first * z)
    return codebook, (codebook[1:] + codebook[:-1]) / 2, distortion


@lru_cache(maxsize=2)
def transform(n):
    signs = np.random.default_rng(3187).choice([-1, 1], n)
    return hadamard(n, dtype=np.float64) * signs[None] / math.sqrt(n)


def allocate(weights, capacity, guarded, gains):
    n, d = weights.shape
    if (
        not np.isfinite(weights).all()
        or np.min(weights) < 0
        or not 0 <= capacity <= n * d * 6
    ):
        raise ValueError("invalid importance or capacity")
    counts = np.zeros((n, d), np.uint8)
    protected = int(0.9 * capacity) if guarded else capacity
    quota, rem = divmod(protected, n)

    def grant(heap, number):
        for _ in range(number):
            _, i, j = heapq.heappop(heap)
            used = int(counts[i, j]) + 1
            counts[i, j] = used
            if used < 6:
                heapq.heappush(heap, (-weights[i, j] * gains[used], i, j))

    pool = []
    for i in range(n):
        offers = [(-x * gains[0], i, j) for j, x in enumerate(weights[i])]
        heapq.heapify(offers)
        grant(offers, quota + int(i < rem))
        pool.extend(offers)
    heapq.heapify(pool)
    grant(pool, capacity - protected)
    return counts


def sensitivities(pair, query, synthesis):
    k, v = pair
    obs, h, d = query.shape
    q = query.reshape(-1, d)
    scores = q @ k.T
    eligible = len(k) - obs + np.repeat(np.arange(obs), h)
    scores[np.arange(len(k))[None] > eligible[:, None]] = -np.inf
    p = softmax(scores, axis=1)
    y = p @ v
    # p_i (1-p_i) (v_i - y_without_i) = p_i (v_i - y)
    v = v[4:]
    power = p[:, 4:] ** 2
    dist = np.sum(v * v, 1)[None] + np.sum(y * y, 1)[:, None] - 2 * (y @ v.T)
    price = (power * np.maximum(dist, 0)).sum(1)
    return np.square(q @ synthesis.T).T @ price, power.sum()


class Packet:
    def __init__(self, z, center, synthesis, depth):
        self.precision = depth.copy()
        self.center = center
        self.synthesis = synthesis
        self.groups = {}
        self.n = len(z)
        for b in range(1, 7):
            ids = depth == b
            if not np.any(ids):
                continue
            rotated = (transform(self.n) @ z[:, ids]).T
            norm = np.linalg.norm(rotated, axis=1)
            _, cuts, _ = levels(self.n, b)
            ix = np.searchsorted(cuts, rotated / np.maximum(norm[:, None], 1e-15))
            stream = np.packbits((ix[..., None] >> np.arange(b)) & 1, bitorder="little")
            self.groups[b] = (norm.astype(np.float16), stream)
        self.nbytes = (
            self.center.nbytes
            + self.precision.nbytes
            + sum(s.nbytes + r.nbytes for s, r in self.groups.values())
        )

    def decode(self):
        z = np.zeros((self.n, len(self.precision)))
        for b, (norm, stream) in self.groups.items():
            idx = np.unpackbits(stream, bitorder="little").reshape(
                len(norm), self.n, b
            ) @ (1 << np.arange(b))
            grid = levels(self.n, b)[0]
            z[:, self.precision == b] = (norm[:, None] * grid[idx]).T
        x = (transform(self.n).T @ z) @ self.synthesis + self.center
        return torch.from_numpy(x).bfloat16()


class Memory:
    def __init__(self, pairs, queries, calibration, budget, guarded, prior_only=False):
        self.n = n = next(iter(pairs.values())).shape[1]
        self.exact = {i: kv[:, :4].clone() for i, kv in pairs.items()}
        sinks = sum(kv.nbytes for kv in self.exact.values())
        self.rows = {}
        matrices = {}
        weights = []
        for i, kv in pairs.items():
            pair = kv.double().numpy()
            if not prior_only:
                q = queries[i].double().numpy()
                live = sensitivities(
                    pair, q, calibration[i, 0]["synthesis"].double().numpy()
                )
            for j, x in enumerate(pair):
                cfg = calibration[i, j]
                center = x[4:].mean(axis=0).astype(np.float16)
                z = (x - center) @ cfg["analysis"].double().numpy()
                z[:4] = 0
                prior = cfg["impact"]
                price = prior if prior_only else 0.75 * prior + 16 / len(q) * live[j]
                weight = (z**2).sum(0) * price
                if guarded:
                    weight *= cfg["response"] / prior
                weights.append(weight)
                matrices[i, j] = (z, center, cfg["synthesis"].numpy())
        available = (budget - sinks - 5 * len(matrices) * 512) // (n // 8)
        gains = -np.diff([1] + [levels(n, b)[2] for b in range(1, 7)])
        depth = allocate(np.stack(weights), available, guarded, gains)
        for key, bits in zip(matrices, depth, strict=True):
            self.rows[key] = Packet(*matrices[key], bits)
        self.nbytes = sinks + sum(r.nbytes for r in self.rows.values())
        if self.nbytes > budget:
            raise ArithmeticError("reference packet exceeds global prefix bound")

    def length(self, layer):
        return self.n

    def ranks(self):
        return [int(np.count_nonzero(r.precision)) for r in self.rows.values()]

    def read(self, layer):
        pair = torch.stack([self.rows[layer, j].decode() for j in range(2)])
        pair[:, :4] = self.exact[layer]
        return pair
