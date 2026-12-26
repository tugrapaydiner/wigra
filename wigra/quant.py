"""Packed CPU codecs for row-addressed associative memory."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from scipy.special import beta, betainc, ndtri

from ._native import apply_codes, bitstream, hadamard, quantize


def pack(codes, bits):
    return torch.from_numpy(bitstream(codes.contiguous().numpy(), bits, False))


def unpack(data, bits):
    return torch.from_numpy(bitstream(data.contiguous().numpy(), bits, True))


@lru_cache(maxsize=64)
def book(width, bits):
    """Lloyd–Max levels for one coordinate of a uniform unit vector."""
    if width < 2 or bits not in (1, 2, 3, 4, 5, 6):
        raise ValueError("unsupported codebook")
    b = (width - 1) / 2
    size = 1 << bits
    centers = ndtri((np.arange(size) + 0.5) / size) / np.sqrt(width)
    for _ in range(1024):
        edges = np.r_[-1, (centers[1:] + centers[:-1]) / 2, 1]
        cdf = 0.5 * (1 + np.sign(edges) * betainc(0.5, b, edges**2))
        tail = np.maximum(0, 1 - edges**2) ** b / (2 * b * beta(0.5, b))
        new = -np.diff(tail) / np.diff(cdf)
        if np.max(abs(centers - new)) < 1e-11:
            centers = new
            break
        centers = new
    levels = torch.from_numpy(centers.astype(np.float32))
    return levels, (levels[1:] + levels[:-1]) * 0.5


@lru_cache(maxsize=8)
def rotation(width, haar):
    rng = np.random.default_rng(3187)
    if haar:
        q, r = np.linalg.qr(rng.standard_normal((width, width)))
        return torch.from_numpy((q * np.sign(r.diagonal())).astype(np.float32))
    return torch.from_numpy(rng.choice([-1.0, 1.0], size=width).astype(np.float32))


def rotate(x, haar, inverse=False):
    a = rotation(x.shape[1], haar)
    if haar:
        return x @ (a.T if inverse else a)
    return torch.from_numpy(hadamard(x.contiguous().numpy(), a.numpy(), inverse))


@dataclass
class Codes:
    bits: int
    data: torch.Tensor
    norms: torch.Tensor

    @classmethod
    def encode(cls, x, bits):
        _levels, cuts = book(x.shape[1], bits)
        norms = x.norm(dim=1, keepdim=True)
        raw = (x / norms.clamp_min(1.0e-15)).contiguous()
        codes = torch.from_numpy(quantize(raw.numpy(), cuts.numpy(), bits))
        return cls(bits, codes, norms.half())

    @property
    def nbytes(self):
        return self.data.nbytes + self.norms.nbytes

    def decode(self, x=None, *, transpose=False):
        """Decode Z or stream a product X Z or X Z^T with one row of scratch."""
        width = self.data.shape[1] * 8 // self.bits
        levels, _ = book(width, self.bits)
        operand = None if x is None else x.contiguous().numpy()
        return torch.from_numpy(
            apply_codes(
                self.data.numpy(),
                levels.numpy(),
                self.norms.float().numpy(),
                self.bits,
                operand,
                transpose,
            )
        )

    def take(self, ids):
        return Codes(
            self.bits, self.data.index_select(0, ids), self.norms.index_select(0, ids)
        )


class Rotated:
    """Low-bit base with optional sparse, rank-one row corrections."""

    def __init__(self, x, bits, *, haar=False, center=True, standardize=True):
        self.haar = haar
        self.center = x.mean(0).half() if center else None
        if center:
            x = x - self.center
        self.scale = (
            x.square().mean(0).clamp_min(1e-10).sqrt().half() if standardize else None
        )
        if standardize:
            x = x / self.scale
        self.base = Codes.encode(rotate(x, haar), bits)
        self.ids = self.extra = None

    def propose(self, x, bits):
        """Encode all candidate innovations temporarily. No dense backup."""
        if self.center is not None:
            x = x - self.center
        if self.scale is not None:
            x = x / self.scale
        return Codes.encode(rotate(x, self.haar) - self.base.decode(), bits)

    def retain(self, candidates, ids):
        self.ids = ids.to(torch.int32).contiguous().clone()
        self.extra = candidates.take(self.ids)

    @property
    def nbytes(self):
        size = self.base.nbytes
        if self.center is not None:
            size += self.center.nbytes
        if self.scale is not None:
            size += self.scale.nbytes
        if self.ids is not None:
            size += self.ids.nbytes + self.extra.nbytes
        return size

    def decode(self, proposal=None):
        z = self.base.decode()
        if proposal is not None:
            z += proposal.decode()
        elif self.extra is not None and self.ids.numel():
            z.index_add_(0, self.ids, self.extra.decode())
        x = rotate(z, self.haar, True)
        if self.scale is not None:
            x *= self.scale
        if self.center is not None:
            x += self.center
        return x


class Asymmetric:
    """KIVI grouping on complete blocks. Remainders belong to the exact tail."""

    def __init__(self, x, key, bits, group):
        self.shape = x.shape
        self.key = key
        self.bits = bits
        self.group = group
        if key:
            x = x.view(-1, group, x.shape[1]).transpose(1, 2)
        blocks = x.reshape(-1, group)
        minimum, maximum = torch.aminmax(blocks, dim=1, keepdim=True)
        self.offset = minimum.half()
        steps = (1 << bits) - 1
        self.step = ((maximum - minimum) / steps).half()
        code = ((blocks - minimum) / self.step.float().clamp_min(1.0e-12)).round()
        self.data = pack(code.clamp_(0, steps).byte(), bits)

    @property
    def nbytes(self):
        return self.data.nbytes + self.offset.nbytes + self.step.nbytes

    def decode(self):
        a = unpack(self.data, self.bits) * self.step.float() + self.offset.float()
        if self.key:
            a = a.view(-1, self.shape[1], self.group).transpose(1, 2)
        return a.reshape(self.shape)


class PageSVD:
    """Independent truncated SVD per completed page, balanced FP16 factors."""

    def __init__(self, x, page, rank):
        self.shape = x.shape
        u, s, vh = torch.linalg.svd(x.view(-1, page, x.shape[1]), full_matrices=False)
        root = s[:, :rank].sqrt()
        self.left = (u[:, :, :rank] * root[:, None, :]).half().contiguous()
        self.right = (vh[:, :rank, :] * root[:, :, None]).half().contiguous()

    @property
    def nbytes(self):
        return self.left.nbytes + self.right.nbytes

    def decode(self):
        return (self.left.float() @ self.right.float()).reshape(self.shape)
