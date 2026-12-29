"""Streaming CPU interface. Inputs are [time, heads, width] and [time, heads]."""

from ._native import RankMemory
from .budget import capacity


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

    The default policy shares rank across heads. The fixed policy assigns
    equal quotas unless supplied. Each head can donate one established
    rank per step, subject to its floor. The cap limits ranks per head.

    weights and a positive diagonal metric scale the predicted loss.
    relative sets the exponent on inverse state energy. A positive anchor
    favors the supplied quotas. friction penalizes rank transfers.
    Set pivots to limit rotations per head to between 1 and 16.

    max_products sets an optional per-token bound on multiplications
    and divisions in the update.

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
        ranks = min(
            ranks, capacity(heads, key_dim, value_dim, max_products, pivots=pivots)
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
