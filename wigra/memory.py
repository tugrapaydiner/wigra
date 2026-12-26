"""Streaming CPU interface. Inputs are [time, heads, width] and [time, heads]."""

from ._native import RankMemory
from .budget import capacity, core_products


def row_bytes(width: int, bits: int) -> int:
    """Storage for a vector, including its quantization scale if used."""
    if bits not in (4, 8, 16, 32) or width <= 0:
        raise ValueError("invalid width or precision")
    return (width * bits + 7) // 8 + (4 if bits < 16 else 0)


def memory(
    heads: int,
    key_dim: int,
    value_dim: int,
    *,
    budget: int,
    bits: int = 32,
    policy: str = "wigra",
    floor: int = 1,
    cap: int | None = None,
    relative: float = 0,
    weights=(),
    quotas=(),
    metric=None,
    anchor: float = 0,
    friction: float = 1,
    pivots: int = 1,
    max_products: int | None = None,
) -> RankMemory:
    """Build a streaming recurrence from a persistent state budget in bytes.

    WIGRA and write_energy allocate dynamically. The packet policy prices
    encoded candidates and solves for the exact number of removals. Its
    trace reports the unscaled loss difference from retaining the full
    encoded expansion, which can be negative. Fixed and spectral use
    equal quotas unless supplied. Rebase recycles a fixed-quota subspace.
    no_rotation restricts planes to their axes. The star policy optimizes
    joint removals on innovation planes. The matching policy adds disjoint
    resident pairs, with fixed_matching as its fixed-width control.
    For wigra and fixed, pivots sets the maximum number of successive
    rotations with the residual innovation (1 to 16). Only the changed
    columns are encoded for the alternative with one fewer rank.
    An attained floor is protected. When several dormant heads start
    writing, their growth toward the floor takes priority over ordinary
    growth. Each head can donate at most one incumbent rank per step.
    The relative exponent scales scores by inverse post-write state energy
    raised to this power. Static weights can encode per-head sensitivity.

    max_products bounds layer-wide scalar multiplications and divisions
    in the plane update, with conservative rounding and transfer costs.
    SVD and rebase controls require a separate computational allowance.

    A positive anchor uses quotas as soft targets. Friction multiplies
    the forecast cost of donating an incumbent rank and must be at least one.

    Pass finite NumPy arrays with normalized keys and gates in [0,1] for
    alpha and [0,2] for beta. The caller supplies query scaling. Use
    run(q,k,v,alpha,beta) for successive chunks and reset() between streams.
    """
    diagonal = []
    if metric is not None:
        import numpy as np

        metric = np.asarray(metric)
        if metric.shape != (heads, key_dim):
            raise ValueError("metric must have shape [heads, key_dim]")
        diagonal = metric.ravel().tolist()
    if cap is None:
        cap = min(key_dim, value_dim)
    unit = row_bytes(key_dim, bits) + row_bytes(value_dim, bits)
    ranks = min((budget - 4 * heads) // unit, cap * heads)
    if max_products is not None:
        if policy in ("rebase", "spectral"):
            raise ValueError("the plane envelope excludes matrix solvers")
        ranks = min(
            ranks,
            capacity(
                heads,
                key_dim,
                value_dim,
                max_products,
                packet=policy == "packet",
                matching=policy in ("star", "matching", "fixed_matching"),
                pivots=pivots,
            ),
        )
    obj = RankMemory(
        heads,
        key_dim,
        value_dim,
        ranks,
        bits,
        policy,
        floor,
        cap,
        relative,
        list(weights),
        list(quotas),
        diagonal,
        anchor,
        friction,
        pivots,
    )
    if obj.state_bytes > budget:
        raise ValueError("allocated state exceeds budget")
    return obj


def matrix(heads, key_dim, value_dim, *, budget, bits=32, policy="gated"):
    """Largest uniform key width that fits, including IA diagonal statistics.

    A reduced-width run takes and normalizes a leading coordinate projection
    of each query and key. Affine transitions require the original width.
    """
    from ._native import MatrixMemory

    for width in range(key_dim, 0, -1):
        nbytes = value_dim * row_bytes(width, bits)
        if policy == "ia":
            nbytes += width * 4
        if heads * nbytes <= budget:
            return MatrixMemory(heads, key_dim, value_dim, width, bits, policy)
    raise ValueError("budget cannot hold one key coordinate")


def reflectors(frame, core):
    """QR reflectors in order of application, rounded once to FP16."""
    import numpy as np

    raw, tau = np.linalg.qr(
        frame[:, :core, :].transpose(0, 2, 1).astype(np.float64), mode="raw"
    )
    vectors = np.triu(raw, 1) + np.eye(core, frame.shape[-1])
    vectors[tau == 0] = 0
    return vectors.astype(np.float16)


def subspace(
    basis,
    key_dim,
    core,
    *,
    budget,
    bits=8,
    residual=True,
    compact=False,
    forecast=None,
    max_products=None,
    **kwargs,
):
    """Retain calibrated value directions and allocate rank in their complement.

    Each input basis has shape [heads, value_dim, value_dim], with
    orthonormal rows in decreasing calibration importance. Only the core
    coefficient matrix is carried for the first core directions.
    Compact mode constructs a new complement using rounded Householder
    vectors for the calibrated core. It saves static frame storage.
    A predictor tuple (coefficients, gain, epsilon) enables conditioned
    allocation. Supply a per-value output gate to conditioned() in that case.
    """
    import numpy as np

    from ._native import SubspaceMemory

    frame = np.asarray(basis, dtype=np.float32)
    if frame.ndim != 3 or frame.shape[1] != frame.shape[2]:
        raise ValueError("invalid frame shape")
    h, e, _ = frame.shape
    if not 1 <= core <= e or (residual and core == e):
        raise ValueError("invalid core rank")
    if not np.allclose(frame @ frame.transpose(0, 2, 1), np.eye(e), atol=1e-5):
        raise ValueError("expected orthonormal value directions")
    available = budget - h * core * row_bytes(key_dim, bits)
    if available < 0:
        raise ValueError("insufficient memory for core")
    if max_products is not None:
        max_products -= core_products(
            h, key_dim, e, core, compact=compact, conditioned=forecast is not None
        )
        if max_products < 0:
            raise ValueError("arithmetic budget cannot hold the core")
    cell = None
    if residual:
        cell = memory(
            h,
            key_dim,
            e - core,
            budget=available,
            bits=bits,
            max_products=max_products,
            **kwargs,
        )
    if compact:
        frame = reflectors(frame, core)
    state = SubspaceMemory(
        h, key_dim, e, core, bits, frame.ravel().tolist(), cell, compact
    )
    if forecast is not None:
        weights, gain, eps = forecast
        if np.shape(weights) != (h, 8) or np.shape(gain) != (h, e):
            raise ValueError("invalid head forecast shape")
        state.set_forecast(
            np.ravel(weights).tolist(), np.ravel(gain).tolist(), float(eps)
        )
    if state.state_bytes > budget:
        raise ValueError("allocated state exceeds budget")
    return state


def periodic(heads, key_dim, value_dim, *, budget, bits=4, group=32, period=1):
    """Channel-aligned rounding with a periodic flush and a charged FP16 buffer."""
    from ._native import PeriodicMemory

    state = PeriodicMemory(heads, key_dim, value_dim, bits, group, period)
    if state.state_bytes > budget:
        raise ValueError("periodic matrix and write buffer exceed budget")
    return state


def associative(
    heads, key_dim, value_dim, *, budget, policy="fifo", bits=4, temperature=24
):
    """Bounded attention over writes. Positive beta appends, zero beta only reads.

    The query is unit norm. A current write participates before eviction.
    The map and pool policies replace exact packed key matches. Pool shares slots and
    decayed heavy-hitter scores across all heads. The sign and Hamming
    policies require unit vectors and store only their signs. Hamming
    lookup compares 64-bit addresses with a single population count.
    """
    from ._native import CacheMemory

    if min(heads, key_dim, value_dim) < 1 or bits not in (1, 2, 4, 8, 16, 32):
        raise ValueError("invalid cache dimensions or precision")

    def stride(n):
        if policy in ("sign", "hamming"):
            return (n + 7) // 8
        return row_bytes(n, bits) if bits >= 4 else (n * bits + 7) // 8 + 4

    unit = (
        stride(key_dim) + stride(value_dim) + (4 if policy in ("pool", "heavy") else 0)
    )
    capacity = (budget // heads - 4) // unit
    state = CacheMemory(heads, key_dim, value_dim, capacity, bits, policy, temperature)
    if state.state_bytes > budget:
        raise ValueError("allocated cache exceeds budget")
    return state
