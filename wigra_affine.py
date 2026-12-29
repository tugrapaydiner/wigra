"""State equilibration for WIGRA's diagonal-plus-rank-one transitions."""

import numpy as np

from wigra import row_bytes, subspace
from wigra.budget import capacity, core_products, plane_products


def row_energy(key, value, decay, left, right):
    """Fit per-key second moments on one dense trajectory starting from zero.

    Sum these statistics over calibration sequences before calling key_scale.
    This offline pass needs a dense state. The decoder uses only the scale.
    """
    key, value, decay, left, right = (
        np.asarray(x, dtype=np.float32) for x in (key, value, decay, left, right)
    )
    if (
        key.ndim != 3
        or value.ndim != 3
        or value.shape[:2] != key.shape[:2]
        or any(a.shape != key.shape for a in (decay, left, right))
    ):
        raise ValueError("expected [time, heads, channels] arrays")
    t, h, d = key.shape
    state = np.zeros((h, d, value.shape[-1]), np.float32)
    energy = np.zeros((h, d), np.float64)
    for i in range(t):
        previous = right[i, :, None, :] @ state
        state *= decay[i, :, :, None]
        state += left[i, :, :, None] * previous
        state += key[i, :, :, None] * value[i, :, None, :]
        energy += np.einsum("hij,hij->hi", state, state)
    if not np.isfinite(energy).all():
        raise FloatingPointError("nonfinite calibration")
    return energy


def key_scale(energy, sensitivity=None):
    """Balance coefficient power against amplification of rounding errors.

    Inputs end in [heads, key_dim]. The default uses uniform sensitivity
    in the rounding model. The allocation metric is specified separately.
    """
    m = np.asarray(energy, dtype=np.float64)
    if m.ndim < 2 or not m.size or not np.isfinite(m).all() or np.any(m < 0):
        raise ValueError("expected nonnegative finite state energy")
    if sensitivity is not None:
        w = np.asarray(sensitivity, dtype=np.float64)
        if w.shape != m.shape or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("expected a positive sensitivity per coordinate")
        m = m / w
    m = m / np.maximum(m.mean(-1, keepdims=True), 1e-20)
    gain = np.maximum(m, 1e-6) ** (-0.25)
    gain /= np.sqrt(np.mean(gain**2, axis=-1, keepdims=True))
    if not np.isfinite(gain).all():
        raise FloatingPointError("nonfinite equilibration")
    return np.clip(gain, 1 / 16, 16).astype(np.float32)


class EquilibratedMemory:
    """INT8 fixed value subspace and an adaptive orthogonal complement.

    Both budgets are totals over heads, for one layer. max_products counts
    the same scalar products and divisions as wigra.budget, including the
    four vector rescalings. Use fixed=True to turn off rank transfers.
    Calibration arrays and the token workspace are accounted separately.
    """

    def __init__(
        self,
        basis,
        core,
        scale,
        metric,
        *,
        budget,
        max_products,
        floor=1,
        cap=None,
        pivots=1,
        quotas=(),
        anchor=0,
        fixed=False,
        weights=(),
        friction=1,
    ):
        frame = np.asarray(basis)
        dscale = np.array(scale, dtype=np.float32, order="C", copy=True)
        cost = np.asarray(metric, dtype=np.float64)
        if dscale.ndim != 2 or not dscale.size or cost.shape != dscale.shape:
            raise ValueError("expected scale and metric of shape [heads, key_dim]")
        if not np.all((dscale >= 1 / 16) & (dscale <= 16)):
            raise ValueError("expected scales in [1/16, 16]")
        h, d = dscale.shape
        if frame.ndim != 3 or frame.shape[0] != h or frame.shape[1] != frame.shape[2]:
            raise ValueError("expected a square frame per head")
        e = frame.shape[-1]
        if not 1 <= core < e:
            raise ValueError("expected a core and nonempty complement")
        if cap is None:
            cap = min(d, e - core)
        rescale = 4 * h * d
        base = rescale + core_products(h, d, e, core, compact=True, conditioned=False)
        ranks = capacity(h, d, e - core, max_products - base, pivots=pivots)
        stride = row_bytes(d, 8) + row_bytes(e - core, 8)
        shared = h * (core * row_bytes(d, 8) + 4)
        ranks = min(ranks, h * cap, (budget - shared) // stride)
        if ranks < max(1, h * floor):
            raise ValueError("budgets cannot hold the rank floor")
        self.residual_columns = ranks
        self.products = base + plane_products(h, d, e - core, ranks, pivots)
        self._memory = subspace(
            frame,
            d,
            core,
            budget=budget,
            bits=8,
            compact=True,
            policy="fixed" if fixed else "wigra",
            pivots=pivots,
            metric=cost / dscale.astype(np.float64) ** 2,
            floor=floor,
            cap=cap,
            quotas=quotas,
            anchor=anchor,
            max_products=max_products - rescale,
            weights=weights,
            friction=friction,
        )
        self._width = e
        self._scale = dscale
        self._scratch = np.empty((4, 1, h, d), np.float32)
        self.state_bytes = self._memory.state_bytes
        if self.state_bytes != shared + ranks * stride or self.products > max_products:
            raise RuntimeError("inconsistent rank budget")
        self.config_bytes = self._memory.config_bytes + dscale.nbytes
        # Include one temporary output and both optional trace rows.
        self.workspace_bytes = (
            self._memory.workspace_bytes + self._scratch.nbytes + 4 * h * (e + 2)
        )

    def share_workspace(self, other):
        """Share only temporary storage across sequential layers."""
        if type(self) is not type(other) or self._scratch.shape != other._scratch.shape:
            return False
        if not self._memory.share_workspace(other._memory):
            return False
        self._scratch = other._scratch
        return True

    def reset(self):
        self._memory.reset()

    def affine(self, q, k, v, decay, left, right, trace=False):
        """Consume contiguous FP32 inputs. Each read sees its current write.

        The returned arrays grow with the requested output. The numerical
        workspace and retained state are independent of sequence length.
        """
        args = q, k, v, decay, left, right
        if any(
            not isinstance(x, np.ndarray)
            or x.dtype != np.float32
            or not x.flags.c_contiguous
            or x.ndim != 3
            for x in args
        ):
            raise ValueError("expected contiguous float32 arrays of rank three")
        t = len(q)
        h, d = self._scale.shape
        if any(x.shape != (t, h, d) for x in (q, k, decay, left, right)) or v.shape != (
            t,
            h,
            self._width,
        ):
            raise ValueError("incompatible affine inputs")
        out = np.empty(v.shape, np.float32)
        if trace:
            ranks = np.empty((t, h), np.int32)
            loss = np.empty((t, h), np.float32)
        query, key, u, w = self._scratch
        for i in range(t):
            np.divide(q[i], self._scale, out=query[0])
            np.multiply(k[i], self._scale, out=key[0])
            np.multiply(left[i], self._scale, out=u[0])
            np.divide(right[i], self._scale, out=w[0])
            y = self._memory.affine(
                query, key, v[i : i + 1], decay[i : i + 1], u, w, trace
            )
            if trace:
                out[i], ranks[i], loss[i] = y[0][0], y[1][0], y[2][0]
            else:
                out[i] = y[0]
            del y
        return (out, ranks, loss) if trace else out
