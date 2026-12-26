"""Conservative arithmetic envelopes for a single recurrent layer and token.

Count scalar multiplications and divisions in the update equations, including
the products inside FMA, but not additions, root/log/exp evaluations, CPU
instructions or bytes moved. Use wall-clock measurements for latency.
"""


def plane_products(heads, key_dim, value_dim, ranks, pivots=1):
    """Worst case with a write at every head and a full rank pool."""
    per_rank = 14 * key_dim + 8 * value_dim + 32
    per_head = 20 * (key_dim + value_dim) + 128
    if not 1 <= pivots <= 16:
        raise ValueError("pivots must be in [1,16]")
    per_rank += (pivots - 1) * (2 * key_dim + 24)
    per_head += (pivots - 1) * (10 * (key_dim + value_dim) + 128)
    return heads * per_head + ranks * per_rank


def core_products(heads, key_dim, value_dim, core, *, compact, conditioned):
    """Price the fixed coefficients, change of frame and optional regression."""
    update = core * (10 * key_dim + 8) + 3 * key_dim + 2 * value_dim
    frame = (4 * value_dim + 2) * core if compact else 2 * value_dim**2
    forecast = 4 * key_dim + 6 * value_dim + 48 if conditioned else 0
    return heads * (update + frame + forecast)


def packet_products(heads, key_dim, value_dim, ranks):
    """Packed differences using at most four rank-one perturbations."""
    return (
        plane_products(heads, key_dim, value_dim, ranks)
        + ranks * (5 * key_dim + 4 * value_dim + 8)
        + heads * (24 * (key_dim + value_dim) + 256)
    )


def matching_products(heads, key_dim, value_dim, ranks):
    """Charge resident planes and three alternative rotated replacements."""
    return (
        plane_products(heads, key_dim, value_dim, ranks)
        + ranks * (key_dim + 32)
        + heads * (20 * (key_dim + value_dim) + 256)
    )


def capacity(
    heads, key_dim, value_dim, maximum, *, packet=False, pivots=1, matching=False
):
    """Maximum pool under the product cap alone, excluding any fixed core."""

    if (packet and matching) or ((packet or matching) and pivots != 1):
        raise ValueError("choose one pricing rule")

    def cost(ranks):
        if matching:
            return matching_products(heads, key_dim, value_dim, ranks)
        if packet:
            return packet_products(heads, key_dim, value_dim, ranks)
        return plane_products(heads, key_dim, value_dim, ranks, pivots)

    base = cost(0)
    step = cost(1) - base
    if maximum < base + step:
        raise ValueError("arithmetic budget cannot hold a nonempty pool")
    return int((maximum - base) // step)
