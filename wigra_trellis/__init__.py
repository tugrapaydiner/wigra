"""Circular trellis coding of rows with a fixed bit budget."""

from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from . import _wigra_trellis as _paths


@lru_cache(maxsize=1)
def _centers():
    """The 10-bit CPTC map and symmetric E2M5 centroids in SealKV, Appendix F."""
    w = np.arange(1024)
    h = (231 * w % 1024) // 16 + (312 * w % 1024) // 16
    cdf = np.cumsum(np.r_[0, np.bincount(h, minlength=127)]) / 1024
    p = (cdf + 1 - cdf[::-1]) / 2
    normal = NormalDist()
    density = np.array([normal.pdf(normal.inv_cdf(q)) if 0 < q < 1 else 0.0 for q in p])
    if np.any(np.diff(p) <= 0):
        raise ArithmeticError("empty centroid cell")
    x = -2 * np.diff(density) / np.diff(p)
    step = np.where(abs(x) >= 4, 1 / 8, np.where(abs(x) >= 2, 1 / 16, 1 / 32))
    levels = (np.rint(x / step) * step).clip(-7.75, 7.75) / 2
    result = levels.astype(np.float32)
    result.flags.writeable = False
    return result


def paths(x, bits, span=16):
    """Return packed codes and the open-path cost at the supplied scale.

    Columns share overlapping ten-bit windows. A constrained second pass
    closes the path over the first and last span columns. In exact arithmetic
    the relaxed cost lower-bounds the best circular squared error for these
    inputs. Both the search and returned costs use FP32.
    """
    a = np.require(x, dtype=np.float32, requirements=["C", "A"])
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return _paths.encode(a, bits, span, _centers())


def unpack(packed, width, bits):
    """Decode the circular bitstream without materializing an index matrix."""
    return _paths.decode(packed, width, bits, _centers())


@dataclass(frozen=True)
class Trellis:
    bits: int
    width: int
    data: np.ndarray
    scales: np.ndarray

    @classmethod
    def encode(cls, x, bits, *, span=16, refit=True):
        a = np.require(x, dtype=np.float32, requirements=["C", "A"])
        if a.ndim != 2 or not a.size:
            raise ValueError("expected a nonempty matrix")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rms = np.sqrt(np.mean(a * a, axis=1, keepdims=True))
            data, _ = paths(a / rms.clip(min=1.0e-15), bits, span)
            if refit:
                y = unpack(data, a.shape[1], bits)
                rms = (y * a).sum(1, keepdims=True) / (y * y).sum(
                    1, keepdims=True
                ).clip(min=1.0e-20)
            scale = rms.astype(np.float16)
        return cls(bits, a.shape[1], data, scale)

    @property
    def nbytes(self):
        return self.data.nbytes + self.scales.nbytes

    def decode(self):
        y = unpack(self.data, self.width, self.bits)
        y *= self.scales.astype(np.float32)
        return y
