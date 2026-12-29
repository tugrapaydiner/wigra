"""CPU adaptation of SealKV for a complete global prefix."""

from functools import lru_cache

import numpy as np
import torch

from wigra import _native
from wigra.cache import PackedKV
from wigra.quant import pack, unpack

from . import paths
from . import unpack as read_paths
from .attention import Work, _path_counts


@lru_cache(maxsize=4)
def _signs(width):
    rng = np.random.default_rng(0)
    return rng.permutation(np.repeat(np.array([-1.0, 1.0], np.float32), width // 2))


def _rotate(x, inverse=False):
    y = _native.hadamard(x.contiguous().numpy(), _signs(x.shape[1]), inverse)
    return torch.from_numpy(y)


class _Sealed:
    def __init__(self, x, bits, block):
        self.shape = x.shape
        self.block = block
        self.bits = bits
        rotated = _rotate(x.float())
        means = torch.stack([s.mean(dim=0) for s in rotated.split(block)])
        self.amplitude = (means.abs().amax(1, keepdim=True) / 7).bfloat16()
        raw = (means / self.amplitude.float().clamp_min(1.0e-30)).round() + 8
        self.means = pack(raw.clamp(0, 15).byte(), 4)
        residual = rotated - self._offsets()
        sigma = residual.std(1, correction=0, keepdim=True).clamp_min(1.0e-12)
        self.scale = (sigma / 2).bfloat16()
        # The path alphabet here is half the amplitude of the E2M5 table.
        z = (2 * residual / sigma).half().float() * 0.5
        self.data, _ = paths(z.numpy(), bits)
        self.nbytes = sum(
            t.nbytes for t in (self.means, self.amplitude, self.scale, self.data)
        )

    def _offsets(self):
        restored = (unpack(self.means, 4).float() - 8) * self.amplitude.float()
        return torch.repeat_interleave(restored, min(self.block, self.shape[0]), dim=0)[
            : self.shape[0]
        ]

    def decode(self):
        x = torch.from_numpy(read_paths(self.data, self.shape[1], self.bits))
        return _rotate(x * (2 * self.scale.float()) + self._offsets(), True)


class _Cache(PackedKV):
    def __init__(self, rows, tails, sinks):
        super().__init__(rows, tails)
        self.sinks = sinks

    def read(self, layer):
        pair = torch.stack([self.rows[layer, i].decode() for i in (0, 1)]).bfloat16()
        exact = self.tails[layer]
        return torch.cat((exact[:, : self.sinks], pair, exact[:, self.sinks :]), dim=1)


@torch.inference_mode()
def seal(pairs, *, budget, max_products, bits=(3, 3), block=128, sinks=4, recent=0):
    """Seal the middle of the prefix, leaving both protected ranges exact.

    Use a separate offset-binary INT4 mean per block and role, including
    any final partial block. The continuation is handled by Bolt's cursor.
    """
    if not all(
        isinstance(x, int) for x in (block, sinks, recent, budget, max_products, *bits)
    ):
        raise TypeError("expected integer parameters")
    if not pairs or len(bits) != 2 or any(b not in range(1, 7) for b in bits):
        raise ValueError("expected paired key and value widths")
    _, n, d = next(iter(pairs.values())).shape
    m = n - sinks - recent
    if (
        min(sinks, recent) < 0
        or not 1 <= m <= 65536
        or not 1 <= block <= 65536
        or not 32 <= d <= 8192
        or d & (d - 1)
    ):
        raise ValueError("invalid block or protected ranges")
    count = (m + block - 1) // block
    payload = (
        4 * (sinks + recent) * d + sum(bits) * m * d // 8 + 4 * m + count * (d + 4)
    )
    if payload * len(pairs) > budget:
        raise ValueError("sealed cache exceeds budget")
    sites, comparisons = _path_counts(d, [(m, b) for _ in pairs for b in bits])
    coordinates = 2 * len(pairs) * m * d
    work = Work(
        24 * coordinates + 127 * sites, 1024 * sites, comparisons, 5 * coordinates
    )
    if work.products > max_products:
        raise ValueError("encoding exceeds arithmetic budget")
    rows, exact = {}, {}
    for layer, pair in pairs.items():
        if (
            pair.shape != (2, n, d)
            or pair.dtype != torch.bfloat16
            or pair.device.type != "cpu"
        ):
            raise ValueError("expected uniform BF16 CPU pairs")
        exact[layer] = torch.cat((pair[:, :sinks], pair[:, n - recent :]), dim=1)
        for j, b in enumerate(bits):
            rows[layer, j] = _Sealed(pair[j, sinks : n - recent], b, block)
    cache = _Cache(rows, exact, sinks)
    cache.work = work
    if cache.nbytes != payload * len(pairs):
        raise ArithmeticError("inconsistent sealed storage")
    return cache
