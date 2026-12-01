"""Exact risk-target counts for two faces under several evaluation profiles."""

from bisect import bisect_left
from collections.abc import Sequence
from fractions import Fraction
from itertools import accumulate
from math import isqrt, lcm

_SparseProfile = tuple[tuple[int, Fraction], ...]


class _PrivateBudgetLowerBound:
    def __init__(self, costs: Sequence[Fraction], floors: Sequence[int], bits: int) -> None:
        self.scale = max(costs)
        roots_and_floors = []
        for cost, floor in zip(costs, floors, strict=True):
            relative = cost / self.scale
            numerator, denominator = isqrt(relative.numerator), isqrt(relative.denominator)
            if numerator**2 == relative.numerator and denominator**2 == relative.denominator:
                root = Fraction(numerator, denominator)
            else:
                root = Fraction(isqrt((relative.numerator << (2 * bits)) // relative.denominator), 1 << bits)
            if root:
                roots_and_floors.append((root, floor))
        self.active = sorted(roots_and_floors, key=lambda item: item[1] / item[0])
        self.roots = list(accumulate((root for root, _ in self.active), initial=Fraction(0)))
        self.floors = list(accumulate((floor for _, floor in self.active), initial=0))
        self.suffix_risks = list(
            reversed(list(accumulate((root**2 / floor for root, floor in reversed(self.active)), initial=Fraction(0))))
        )

    def extra(self, target: Fraction) -> Fraction:
        normalized = target / self.scale
        if normalized >= self.suffix_risks[0]:
            return Fraction(0)

        def next_inactive(index: int) -> bool:
            root, floor = self.active[index]
            return self.roots[index] * root <= (normalized - self.suffix_risks[index]) * floor

        end = bisect_left(range(1, len(self.active)), True, key=next_inactive) + 1
        return self.roots[end] ** 2 / (normalized - self.suffix_risks[end]) - self.floors[end]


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
