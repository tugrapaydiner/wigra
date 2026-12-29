"""Independent NumPy controller, circular encoder and cache decoder for Bolt."""

import heapq
from functools import lru_cache

import numpy as np
import torch
from scipy.special import ndtri, softmax


@lru_cache(maxsize=1)
def table():
    states = np.arange(1024)
    bucket = sum((a * states // 16) % 64 for a in (231, 312))
    mass = np.bincount(bucket)
    edge = np.r_[0, np.cumsum(mass + mass[::-1]) / (2 * len(bucket))]
    pdf = np.exp(-0.5 * ndtri(edge) ** 2) / np.sqrt(2 * np.pi)
    mean = -np.diff(pdf) / np.diff(edge)
    grid = np.where(abs(mean) >= 2, 16.0, np.where(abs(mean) >= 1, 32.0, 64.0))
    return (np.rint(mean * grid) / grid).clip(-3.875, 3.875).astype(np.float32)[bucket]


def _trace(x, bits, initial=None, final=None):
    rows, n = x.shape
    moves = 1 << bits
    states = 1024 // moves
    a = np.arange(rows)
    word = table()
    # Keep all state costs. Recover only the winning link for each
    # element of the selected path by repricing its incoming windows.
    costs = np.empty((n + 1, states, rows), np.float32)
    if initial is None:
        costs[0] = 0
    else:
        costs[0] = np.inf
        costs[0, initial, a] = 0
    edges = np.empty((1024, rows), np.float32)
    source = edges.reshape(moves, states, rows)
    target = edges.reshape(states, moves, rows)
    for t, y in enumerate(np.ascontiguousarray(x.T)):
        np.subtract(word[:, None], y, out=edges)
        np.square(edges, out=edges)
        source += costs[t]
        np.min(target, axis=1, out=costs[t + 1])
    state = costs[n].argmin(0) if final is None else final.astype(int)
    if not np.isfinite(costs[n, state, a]).all():
        raise ArithmeticError("no connecting path")
    path = np.empty((rows, n + 1), np.uint16)
    path[:, n] = state
    labels = np.empty_like(x, dtype=np.uint8)
    low = np.arange(moves)[:, None]
    for t in reversed(range(n)):
        windows = moves * state + low
        candidates = costs[t, windows % states, a] + np.square(word[windows] - x[:, t])
        step = candidates.argmin(0)
        labels[:, t] = step
        state = (moves * state + step) % states
        path[:, t] = state
    if initial is not None and not np.array_equal(state, initial):
        raise ArithmeticError("inconsistent initial state")
    return labels, path


def pack(x, bits):
    """Solve the open chain and then connect its two interior endpoints."""
    count, n = x.shape
    if bits not in range(1, 7) or n < 32 or n % 8:
        raise ValueError("unsupported precision or row length")
    output = np.empty((count, n * bits // 8), dtype=np.uint8)
    middle = np.r_[n - 16 : n, 0:16]
    limit = max(1, min(128, (128 << 20) // (4 * (n + 1) * (1024 >> bits))))
    for start in range(0, count, limit):
        data = x[start : start + limit]
        codes, states = _trace(data, bits)
        edge, _ = _trace(data[:, middle], bits, states[:, n - 16], states[:, 16])
        codes[:, middle] = edge
        planes = (codes[..., None] >> np.arange(bits, dtype=np.uint8)) & 1
        output[start : start + len(data)] = np.packbits(
            planes.reshape(len(data), -1), axis=1, bitorder="little"
        )
    return output


def unpack(raw, bits):
    data = np.unpackbits(raw, axis=1, bitorder="little")
    wrapped = np.pad(data, ((0, 0), (0, 9)), mode="wrap")
    windows = np.lib.stride_tricks.sliding_window_view(wrapped, 10, axis=1)
    index = windows[:, ::bits] @ (1 << np.arange(10, dtype=np.uint16))
    return table()[index]


def _walsh(x, inverse=False):
    """Signed, orthonormal Walsh transform by tensor reshaping."""
    count, n = x.shape
    signs = np.random.default_rng(3187).choice([-1.0, 1.0], n)
    work = x.astype(np.float64)
    if not inverse:
        work *= signs
    h = 1
    while h < n:
        blocks = work.reshape(count, -1, 2, h)
        lower, upper = blocks[:, :, 0], blocks[:, :, 1]
        temp = lower - upper
        lower += upper
        upper[:] = temp
        h *= 2
    if inverse:
        work *= signs
    return work / np.sqrt(n)


def _prices(pair, probe, synthesis):
    """Token prices using the ordinary softmax Jacobian in double precision."""
    k, v = pair
    n, d = k.shape
    length, heads, _ = probe.shape
    q = probe.reshape(-1, d)
    index = np.repeat(np.arange(n - length, n), heads)
    logits = q @ k.T
    logits[np.arange(n)[None, :] > index[:, None]] = -np.inf
    p = softmax(logits, axis=1)
    y = p @ v
    distance = (
        np.sum(v * v, axis=1) + np.sum(y * y, axis=1, keepdims=True) - 2 * (y @ v.T)
    )
    key = ((p**2 * np.maximum(0, distance)).T @ ((q @ synthesis.T) ** 2)).T
    value = np.sum(p**2, axis=0, keepdims=True)
    return key, value


def allocate(cost, reductions, planes):
    """Merge six-bit refinement lists with a field floor using a heap."""
    fields = len(cost)
    widths = np.zeros_like(cost, dtype=np.uint8)
    mandatory = int(0.9 * planes)
    floor, extra = divmod(mandatory, fields)
    free = []

    def take(queue):
        _, i, j = heapq.heappop(queue)
        widths[i, j] += 1
        b = int(widths[i, j])
        if b < len(reductions):
            heapq.heappush(queue, (-float(cost[i, j] * reductions[b]), i, j))

    for i, u in enumerate(cost):
        local = [(-float(p * reductions[0]), i, j) for j, p in enumerate(u)]
        heapq.heapify(local)
        for _ in range(floor + int(i < extra)):
            take(local)
        free.extend(local)
    heapq.heapify(free)
    for _ in range(planes - mandatory):
        take(free)
    return widths


def choose(z, w, reductions, planes):
    """Solve the rounded gain subproblems in log coordinates."""
    a = np.square(z)
    noise = np.r_[1.0, 1.0 - np.cumsum(reductions)]
    gain = np.ones((len(z), z.shape[2]), np.float16)
    best = np.inf
    accepted = None
    for iteration in range(3):
        scale = gain.astype(np.float64) ** 2
        magnitude = np.einsum("fdt,ft->fd", a, scale)
        price = np.einsum("fdt,ft->fd", w, 1 / scale)
        widths = allocate(magnitude * price, reductions, planes)
        remaining = noise[widths]
        loss = (remaining * price * magnitude).sum()
        if loss >= best:
            break
        best = loss
        accepted = (widths, gain)
        if iteration == 2:
            break
        left = scale * np.einsum("fd,fdt->ft", remaining * price, a)
        right = np.einsum("fd,fdt->ft", remaining * magnitude, w) / scale
        change = (np.log(right.clip(min=1e-35)) - np.log(left.clip(min=1e-35))) / 8
        gain = (gain * np.exp(change)).clip(0.25, 4.0).astype(np.float16)
    if accepted is None:
        raise ArithmeticError("invalid price update")
    return accepted


class Field:
    """One set of packed rows and its fitted inverse transform."""

    def __init__(self, synthesis, center, z, widths, gain):
        self.synthesis = synthesis
        self.center = center
        self.widths = widths.copy()
        self.gain = gain.copy()
        self.nbytes = widths.nbytes + center.nbytes + gain.nbytes
        self.groups = {}
        for b in range(1, 7):
            active = widths == b
            if not np.any(active):
                continue
            a = _walsh(z[active] * gain)
            rms = np.sqrt(np.mean(a * a, axis=1, keepdims=True))
            raw = pack((a / rms.clip(min=1e-15)).astype(np.float32), b)
            y = unpack(raw, b).astype(np.float64)
            scale = ((a * y).sum(1) / (y * y).sum(1).clip(min=1e-20)).astype(np.float16)
            if not np.isfinite(scale).all():
                raise ArithmeticError("invalid code scale")
            self.groups[b] = raw, scale
            self.nbytes += raw.nbytes + scale.nbytes

    def decode(self):
        x = np.zeros((len(self.widths), len(self.gain)))
        for b, (raw, scale) in self.groups.items():
            x[self.widths == b] = unpack(raw, b).astype(np.float64) * scale[:, None]
        return (_walsh(x, inverse=True) / self.gain).T @ self.synthesis + self.center


class Packet:
    """Independent balanced cache with the ordinary model cursor interface."""

    def __init__(self, pairs, probes, fit, reductions, *, live=True):
        positions = 4
        sources = sorted(pairs)
        n, d = pairs[sources[0]].shape[1:]
        fields = 2 * len(sources)
        overhead = fields * (d * (5 + 2 * positions) + 2 * n)
        planes = (n * 1200 - overhead) // (n // 8)
        if (
            n not in (1024, 2048)
            or d != 512
            or fields != 6
            or not 0 < planes <= fields * d * 6
        ):
            raise ValueError("invalid prefix dimensions")
        maps = []
        features = []
        centers = []
        synth = []
        keys = []
        for i in sources:
            pair = pairs[i].double().numpy()
            if live:
                q = probes[i][-8:].double().numpy()
                if len(q) != 8:
                    raise ValueError("incomplete causal probes")
                sensitivity = _prices(pair, q, fit[i, 0]["synthesis"].double().numpy())
            for j, x in enumerate(pair):
                params = fit[i, j]
                baseline = np.full((d, n), 1.0 / (n - positions))
                if live:
                    ref = np.asarray(params["reference"], dtype=np.float64).reshape(
                        -1, 1
                    )
                    baseline = 0.75 * baseline + 2.0 * sensitivity[j] / ref
                baseline[:, :positions] = 0.0
                maps.append(params["weight"].double().numpy()[:, None] * baseline)
                center = x[positions:].mean(0).astype(np.float16)
                z = ((x - center) @ params["analysis"].double().numpy()).T
                z[:, :positions] = 0.0
                features.append(z)
                centers.append(center)
                synth.append(params["synthesis"].double().numpy())
                keys.append((i, j))
        widths, gain = choose(
            np.stack(features),
            np.stack(maps),
            np.asarray(reductions, dtype=np.float64),
            planes,
        )
        self.rows = {
            key: Field(*args)
            for key, *args in zip(
                keys, synth, centers, features, widths, gain, strict=True
            )
        }
        self.exact = {i: pairs[i][:, :positions].clone() for i in sources}
        self.nbytes = sum(r.nbytes for r in self.rows.values()) + sum(
            v.nbytes for v in self.exact.values()
        )
        expected = overhead - 2 * int((widths == 0).sum()) + planes * (n // 8)
        if not self.nbytes == expected <= 1200 * n:
            raise ArithmeticError("inconsistent packed length")

    def length(self, i):
        return len(self.rows[i, 0].gain)

    def read(self, i):
        x = np.stack([self.rows[i, j].decode() for j in (0, 1)])
        y = torch.from_numpy(x).bfloat16()
        y[:, : self.exact[i].shape[1]] = self.exact[i]
        return y
