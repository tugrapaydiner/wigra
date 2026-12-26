"""Exact arithmetic for the isotropic Hamming bound in THEORY.md."""

from fractions import Fraction
from itertools import accumulate, pairwise
from math import comb, factorial

D = 64
PI_LOWER = Fraction(314159, 100000)
E_UPPER = Fraction(271829, 100000)
KEY_LIMIT = Fraction(3336, 10**13)
WORD_LIMIT = Fraction(4, 10**12)


def gamma_factor(n):
    """Gamma(n/2), divided by sqrt(pi) for odd n."""
    j, odd = divmod(n, 2)
    if odd:
        return Fraction(factorial(2 * j), 4**j * factorial(j))
    return Fraction(factorial(j - 1))


def flip_bound(k):
    """Probability of flips on k prescribed coordinates, radius 1/5."""
    k = min(k, D - 2)
    return gamma_factor(D) ** 2 / (
        gamma_factor(D - k) * gamma_factor(D + k) * 5**k * PI_LOWER ** (k + k % 2)
    )


def competitor_bound():
    """Newton expansion of the binomial CDF evaluated at the flip count."""
    diff = list(accumulate(comb(D, j) for j in range(D + 1)))
    total = Fraction()
    for k in range(D + 1):
        total += max(diff[0], 0) * comb(D, k) * flip_bound(k)
        diff = [b - a for a, b in pairwise(diff)]
    return total / 2**D


def word_bound_squared():
    """Square to evaluate the cap bound with rational arithmetic."""
    a = Fraction(1, 5)
    b = Fraction(189, 160)
    integral = (b**2 + 2 * a) / (b**3 + 3 * a * b)
    # exp(49.6) = exp(50) / exp(0.4), with three terms below exp(0.4).
    exponential = E_UPPER**50 / Fraction(37, 25)
    return Fraction(5, 9) ** 63 * exponential * (2 * integral**2 / PI_LOWER) ** D / 4


def bounds():
    """Limits for one probe and joint success on both routes of 1,536 streams."""
    if competitor_bound() >= KEY_LIMIT or word_bound_squared() >= WORD_LIMIT**2:
        raise ArithmeticError("insufficient precision in the probability bounds")
    per_probe = 175 * KEY_LIMIT + 255 * WORD_LIMIT
    comparisons = 896 * 65 + 1008 * (131 + 197 + 263)
    per_stream = comparisons * KEY_LIMIT + 256 * 255 * WORD_LIMIT
    success = (1 - per_stream) ** 1536
    return per_probe, per_stream, success


if __name__ == "__main__":
    probe, stream, joint = bounds()
    # The error bounds are terminating decimals. Round success down.
    for label, limit in (
        ("Single-probe error", probe),
        ("Any error in one paired stream", stream),
    ):
        digits, remainder = divmod(10**14 * limit, 1)
        if remainder:
            raise ArithmeticError("inexact decimal")
        print(f"{label} < 0.{digits:014d}")
    print(f"All paired streams correct > 0.{int(joint * 10**6):06d}")
