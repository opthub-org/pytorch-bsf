"""Admissible saddle weights for continuous point-cell risk."""

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction


def _continuous_box_weights(lower: Sequence[Fraction], upper: Sequence[Fraction]) -> list[Fraction]:
    """Find the admissible vector with largest sum of square roots."""
    changes: defaultdict[Fraction, int] = defaultdict(int)
    for lo, hi in zip(lower, upper, strict=True):
        changes[lo] += 1
        changes[hi] -= 1
    mass = sum(lower, Fraction(0))
    slope = 0
    left = Fraction(0)
    for right, change in sorted(changes.items()):
        next_mass = mass + (right - left) * slope
        if next_mass >= 1:
            level = left + (1 - mass) / slope
            return [min(hi, max(lo, level)) for lo, hi in zip(lower, upper, strict=True)]
        left, mass, slope = right, next_mass, slope + change
    raise AssertionError("A non-fixed probability box must reach mass one.")
