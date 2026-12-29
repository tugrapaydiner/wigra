"""State equilibration for WIGRA's diagonal-plus-rank-one transitions."""

import numpy as np
from _wigra_affine import run as _centered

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


def _check_inputs(args, shape, width):
    q, k, v, decay, left, right = args
    if any(
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or not x.flags.c_contiguous
        or x.ndim != 3
        for x in args
    ):
        raise ValueError("expected contiguous float32 arrays of rank three")
    t = len(q)
    h, d = shape
    if any(x.shape != (t, h, d) for x in (q, k, decay, left, right)) or v.shape != (
        t,
        h,
        width,
    ):
        raise ValueError("incompatible affine inputs")
    return t, h


def rebase_products(key_dim, value_dim, quotas):
    """Bound one-write graph solves at fixed ranks, including the INT8 update.

    The dimensions here describe the residual only. Charge a full update
    and reduction for every head, even when no new direction appears.
    """
    dims = np.asarray([key_dim, value_dim])
    widths = np.asarray(quotas)
    if (
        dims.dtype.kind not in "iu"
        or np.any(dims < 1)
        or widths.dtype.kind not in "iu"
        or widths.ndim != 1
    ):
        raise ValueError("expected positive dimensions and integer quotas")
    d, w = map(int, dims)
    q = tuple(int(x) for x in quotas)
    if not q or any(r < 0 or r > min(d, w) for r in q):
        raise ValueError("expected feasible per-head ranks")
    total = plane_products(len(q), d, w, sum(q))
    for r in q:
        n = r + 1
        gram = d * n * (n + 1)
        solve = r * (r + 1) * (r + 2) // 6 + r * (r + 2)
        reflect = n * (2 * d + 6 * w + 40)
        total += gram + solve + reflect + 2 * d
    return total


class EquilibratedMemory:
    """INT8 fixed value subspace and an adaptive orthogonal complement.

    Both budgets are totals over heads, for one layer. max_products counts
    the same scalar products and divisions as wigra.budget, including the
    four vector rescalings. Use fixed=True to turn off rank transfers.
    With fixed quotas, rebase=True selects a one-write ridge solve.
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
        rebase=False,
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
        stride = row_bytes(d, 8) + row_bytes(e - core, 8)
        shared = h * (core * row_bytes(d, 8) + 4)
        ranks = min(h * cap, (budget - shared) // stride)
        if rebase:
            if not fixed or pivots != 1 or np.shape(quotas) != (h,):
                raise ValueError("rebase requires fixed quotas and no refinement")
            products = rebase_products(d, e - core, quotas)
            if sum(map(int, quotas)) != ranks:
                raise ValueError("expected integer quotas filling the pool")
            if base + products > max_products:
                raise ValueError("quota profile exceeds the rebase product cap")
        else:
            ranks = min(
                ranks, capacity(h, d, e - core, max_products - base, pivots=pivots)
            )
            products = plane_products(h, d, e - core, ranks, pivots)
        if ranks < max(1, h * floor):
            raise ValueError("budgets cannot hold the rank floor")
        self.residual_columns = ranks
        self.products = base + products
        self._memory = subspace(
            frame,
            d,
            core,
            budget=budget,
            bits=8,
            compact=True,
            policy="rebase" if rebase else "fixed" if fixed else "wigra",
            pivots=pivots,
            metric=cost / dscale.astype(np.float64) ** 2,
            floor=floor,
            cap=cap,
            quotas=quotas,
            anchor=anchor,
            max_products=None if rebase else max_products - rescale,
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
        t, h = _check_inputs(args, self._scale.shape, self._width)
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


def value_scale(response):
    """Fit a value scale from nonnegative channel sensitivities, per head."""
    w = np.asarray(response, dtype=np.float64)
    if w.ndim < 2 or not w.size or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("expected nonnegative finite value sensitivities")
    normalized = w / np.maximum(w.mean(axis=-1, keepdims=True), 1e-20)
    gain = np.maximum(normalized, 1e-6) ** 0.25
    gain /= np.sqrt(np.mean(gain**2, axis=-1, keepdims=True))
    if not np.isfinite(gain).all():
        raise FloatingPointError("nonfinite value scale")
    return np.clip(gain, 1 / 8, 8).astype(np.float32)


def _reflector(scale):
    u = np.array(scale, dtype=np.float64, copy=True)
    if u.ndim < 2 or not u.size or u.shape[-1] < 3:
        raise ValueError("expected at least three channels per head")
    if not np.all((u >= 1 / 8) & (u <= 8)):
        raise ValueError("expected value scales in [1/8, 8]")
    u[..., -1] += np.linalg.norm(u, axis=-1)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return u


def centered_basis(moment, scale):
    """Principal axes after discarding the direction removed by GroupNorm.

    Supply a sum of uncentered outer products of value writes per head.
    The input and output frames differ in dimension by one.
    """
    u = _reflector(scale)
    e = u.shape[-1]
    m = np.asarray(moment, dtype=np.float64)
    if m.shape != (*u.shape, e) or not np.isfinite(m).all():
        raise ValueError("expected a finite square moment per head")
    if not np.allclose(m, m.swapaxes(-1, -2), atol=1e-10, rtol=1e-8):
        raise ValueError("expected symmetric moments")
    projection = np.eye(e)[:-1] - 2 * u[..., :-1, None] * u[..., None, :]
    projection *= np.asarray(scale, dtype=np.float64)[..., None, :]
    z = projection @ m @ projection.swapaxes(-1, -2)
    axes = np.linalg.eigh(z)[1].swapaxes(-1, -2)
    return np.ascontiguousarray(axes[..., ::-1, :], np.float32)


class CenteredMemory:
    """Equilibrated memory for reads followed by per-head mean subtraction.

    Raw reads are equivalent modulo a constant per head before compression.
    The direct value branch of a recurrent layer must keep its original input.
    """

    def __init__(
        self, basis, core, scale, metric, value_gain, *, budget, max_products, **policy
    ):
        gain = np.array(value_gain, dtype=np.float32, order="C", copy=True)
        if gain.ndim != 2:
            raise ValueError("expected [heads, value_dim] value scales")
        h, e = gain.shape
        if np.shape(basis) != (h, e - 1, e - 1):
            raise ValueError("expected a reduced basis per head")
        self._u = _reflector(gain).astype(np.float32)
        self._gain = gain
        # Two diagonal maps, two dot products including a factor of two,
        # and two scaled vector additions.
        overhead = h * (6 * e + 2)
        cell = EquilibratedMemory(
            basis,
            core,
            scale,
            metric,
            budget=budget,
            max_products=max_products - overhead,
            **policy,
        )
        self.residual_columns = cell.residual_columns
        self.products = cell.products + overhead

        self._memory = cell._memory
        self._scale = cell._scale
        self.state_bytes = cell.state_bytes
        self.config_bytes = cell.config_bytes + self._u.nbytes + self._gain.nbytes
        # Four transformed key vectors, two reduced value vectors per head
        # and one scratch row for the reflection. The final output doubles
        # as temporary storage for the full value vector.
        work = 4 * self._scale.size + 2 * h * (e - 1) + e
        self.workspace_bytes = self._memory.workspace_bytes + work * 4

    def share_workspace(self, other):
        if type(self) is not type(other) or self._gain.shape != other._gain.shape:
            return False
        return self._memory.share_workspace(other._memory)

    def reset(self):
        self._memory.reset()

    def affine(self, q, k, v, decay, left, right, trace=False):
        """Run contiguous FP32 inputs, returning full-width reads for GroupNorm."""
        args = q, k, v, decay, left, right
        _check_inputs(args, self._scale.shape, self._gain.shape[1])
        return _centered(self._memory, self._scale, self._gain, self._u, *args, trace)


def _head_products(core, rank):
    """Conservative single-head charge at the incoming residual rank."""
    d, e = 64, 63
    n, w = rank + 1, e - core
    transforms = 4 * d + 6 * (e + 1) + 2
    base = core_products(1, d, e, core, compact=True, conditioned=False)
    update = n * (7 * d + 8 * w + 8) + 8 * (d + w) + 128
    gram = d * n + d * n * (n + 1) // 2
    triangular = n * (n + 1) * (n + 2) // 6
    search = 2 * triangular + 4 * n * n + 2 * n + 48 * n + 128
    rotations = 4 * n * (d + w) + 12 * n + 16
    return transforms + base + update + gram + search + rotations


def ritz_products(heads, core, slots, floor):
    """Maximum layer bound with a reserved minimum per head, even at reset."""
    args = heads, core, slots, floor
    if any(not isinstance(x, (int, np.integer)) for x in args):
        raise TypeError("expected integer dimensions and capacity")
    heads, core, slots, floor = map(int, args)
    top = 63 - core
    if not (
        1 <= heads <= 128
        and 1 <= core < 63
        and 1 <= floor <= top
        and heads * floor <= slots <= heads * top
    ):
        raise ValueError("infeasible residual pool")
    # The full complement has no room for another basis vector.
    # The worst cost is reached at n=min(rank+1,63-core).
    top -= 1
    slots = min(slots, heads * top)
    if top <= floor:
        return heads * _head_products(core, top)
    full, extra = divmod(slots - heads * floor, top - floor)
    low = _head_products(core, floor)
    return (
        full * _head_products(core, top)
        + (heads - full) * low
        + _head_products(core, floor + extra)
        - low
    )


def iteration_charges(core):
    """Three inverse iterations at each possible incoming residual rank."""
    if not isinstance(core, (int, np.integer)) or not 1 <= core < 63:
        raise ValueError("invalid protected rank")
    width = 63 - int(core)
    return [
        _head_products(int(core), n - 1) + 4 * n * n + 20 * n + 4
        for n in (min(rank + 1, width) for rank in range(width + 1))
    ]


class RitzMemory(CenteredMemory):
    """A centered INT8 pool with two candidate directions per head.

    The candidate span contains the one-write ridge direction and a second
    direction from the inverse Gram diagonal. Both decisions are made before
    rounding. The full layer shares one byte cap and one product cap per token.
    Set fixed=True and graph=True for the one-direction ridge control.
    Set energy=True to price admission using the squared write norm.
    With iterations=3, apply two more inverse steps to the trial span
    when every head can be refined within the layer product cap.
    The fixed graph control can always afford those two steps.
    With pivoted=True, take a diagonal pivot and a second pivot on
    the Schur complement. A single cut can still use the write ray.
    Each RWKV-7 head uses 64 key and 64 value coordinates.
    """

    def __init__(
        self,
        basis,
        core,
        scale,
        metric,
        value_gain,
        *,
        budget,
        max_products,
        quotas,
        floor=1,
        fixed=False,
        energy=False,
        graph=False,
        iterations=1,
        pivoted=False,
        anchor=3.0,
        weights=(),
    ):
        from _wigra_affine import Ritz

        from wigra.memory import reflectors

        gain = np.array(value_gain, dtype=np.float32, order="C", copy=True)
        self._scale = np.array(scale, dtype=np.float32, order="C", copy=True)
        frame = np.asarray(basis, dtype=np.float32)
        cost = np.asarray(metric, dtype=np.float64)
        if (
            gain.ndim != 2
            or gain.shape[-1] != 64
            or gain.shape != self._scale.shape
            or cost.shape != gain.shape
        ):
            raise ValueError("expected one scale and metric per channel")
        if not np.all((self._scale >= 1 / 16) & (self._scale <= 16)):
            raise ValueError("invalid key scales")
        h = len(gain)
        if frame.shape != (h, 63, 63) or not np.allclose(
            frame @ frame.transpose(0, 2, 1), np.eye(63), atol=1e-5
        ):
            raise ValueError("expected orthonormal frames in 63 dimensions")
        q = np.asarray(quotas)
        if q.shape != (h,) or q.dtype.kind not in "iu":
            raise ValueError("expected integer quotas per head")
        n = sum(map(int, q))
        self.products = ritz_products(h, core, n, floor)
        if not self.products <= max_products:
            raise ValueError("pool exceeds product cap")
        core = int(core)
        if not isinstance(iterations, (int, np.integer)) or iterations not in (1, 3):
            raise ValueError("expected one or three inverse iterations")
        options = ()
        if iterations == 3:
            if not isinstance(max_products, (int, np.integer)):
                raise ValueError("expected an integer product limit")
            table = [] if graph else iteration_charges(core)
            if table:
                self.products = min(
                    int(max_products), max(self.products, h * table[-1])
                )
            options = (self.products, table)
        if pivoted:
            if graph:
                raise ValueError("the graph control cannot select a pivot pair")
            options = (*(options or (0, [])), True)
        expected = h * (4 + 68 * core) + (135 - core) * n
        if not expected <= budget:
            raise ValueError("pool exceeds storage cap")
        self.residual_columns = n
        self._gain = gain
        self._u = _reflector(gain).astype(np.float32)
        metric = cost / self._scale.astype(np.float64) ** 2
        vectors = reflectors(frame, core)
        self._memory = Ritz(
            h,
            core,
            n,
            int(floor),
            fixed,
            energy,
            anchor,
            q.tolist(),
            list(weights) if len(weights) else [1.0] * h,
            metric.ravel().tolist(),
            vectors.ravel().tolist(),
            graph,
            *options,
        )
        self.state_bytes = self._memory.state_bytes
        if self.state_bytes != expected:
            raise ArithmeticError("inconsistent packed capacity")
        self.config_bytes = (
            self._memory.config_bytes
            + self._scale.nbytes
            + gain.nbytes
            + self._u.nbytes
        )
        work = 4 * self._scale.size + 2 * h * 63 + 64
        self.workspace_bytes = self._memory.workspace_bytes + work * 4
