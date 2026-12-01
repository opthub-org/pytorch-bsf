"""Exact risk-target counts for two faces under several evaluation profiles."""

from collections.abc import Sequence
from fractions import Fraction
from math import isqrt, lcm

_SparseProfile = tuple[tuple[int, Fraction], ...]


def _feasible_first_counts(
    budget: int,
    floors: tuple[int, int],
    profiles: Sequence[tuple[int, int, int]],
) -> tuple[int, int] | None:
    lower, upper = floors[0], budget - floors[1]
    for target, first, second in profiles:
        linear = second - first - target * budget
        discriminant = linear**2 - 4 * target * first * budget
        if discriminant < 0:
            return None
        radius = isqrt(discriminant)
        width = 2 * target
        lower = max(lower, -((linear + radius) // width))
        upper = min(upper, (radius - linear) // width)
        if lower > upper:
            return None
    return lower, upper


def _minimum_two_face_robust_counts(
    coefficients: Sequence[tuple[Fraction, Fraction]],
    floors: tuple[int, int],
    target: Fraction,
) -> tuple[int, int]:
    """Return counts of smallest total meeting every rational risk constraint."""
    scaled = []
    for first, second in coefficients:
        values = (target, first, second)
        scale = lcm(*(int(value.denominator) for value in values))
        a, b, c = (int(value.numerator) * (scale // int(value.denominator)) for value in values)
        scaled.append((a, b, c))
    # Each risk contribution individually must meet the target.
    floors = (
        max(floors[0], max(-(-first // target) for target, first, _ in scaled)),
        max(floors[1], max(-(-second // target) for target, _, second in scaled)),
    )
    equal = max(-(-(first + second) // target) for target, first, second in scaled)
    lower, upper = sum(floors), sum(max(floor, equal) for floor in floors)
    while lower < upper:
        middle = (lower + upper) // 2
        if _feasible_first_counts(middle, floors, scaled) is None:
            lower = middle + 1
        else:
            upper = middle
    counts = _feasible_first_counts(lower, floors, scaled)
    assert counts is not None
    return counts[0], lower - counts[0]
