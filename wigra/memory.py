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
) -> RankMemory:
    """Build a streaming recurrence from a persistent state budget in bytes.

    WIGRA and write_energy allocate dynamically. Fixed and spectral use
    equal quotas unless supplied. no_rotation restricts planes to their axes.
    The relative exponent scales scores by inverse post-write state energy
    raised to this power. Static weights can encode per-head sensitivity.

    Pass finite NumPy arrays with normalized keys and gates in [0,1] for
    alpha and [0,2] for beta. The caller supplies query scaling. Use
    run(q,k,v,alpha,beta) for successive chunks and reset() between streams.
    """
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
    )
    if obj.state_bytes > budget:
        raise ValueError("allocated state exceeds budget")
    return obj
