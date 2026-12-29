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


def capacity(heads, key_dim, value_dim, maximum, *, pivots=1):
    """Maximum rank pool under the arithmetic budget."""
    base = plane_products(heads, key_dim, value_dim, 0, pivots)
    step = plane_products(heads, key_dim, value_dim, 1, pivots) - base
    if maximum < base + step:
        raise ValueError("arithmetic budget cannot hold a nonempty pool")
    return int((maximum - base) // step)
