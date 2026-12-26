"""Streaming CPU interface. Inputs are [time, heads, width] and [time, heads]."""

from ._native import RankMemory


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
) -> RankMemory:
    """Build a streaming recurrence from a persistent state budget in bytes.

    WIGRA and write_energy allocate dynamically. Fixed and spectral use
    equal quotas unless supplied. no_rotation restricts planes to their axes.
    The relative exponent scales scores by inverse post-write state energy
    raised to this power. Static weights can encode per-head sensitivity.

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
