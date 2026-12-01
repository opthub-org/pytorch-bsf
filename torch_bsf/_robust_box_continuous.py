"""Admissible saddle weights for homogeneous continuous chart risk."""

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction


def _continuous_box_weights(
    lower: Sequence[Fraction], upper: Sequence[Fraction], scales: Sequence[Fraction] | None = None
) -> list[Fraction]:
    """Maximize the sum of square roots of each weight times its chart scale."""
    if scales is None:
        scales = [Fraction(1)] * len(lower)
    changes: defaultdict[Fraction, Fraction] = defaultdict(Fraction)
    for lo, hi, scale in zip(lower, upper, scales, strict=True):
        changes[lo / scale] += scale
        changes[hi / scale] -= scale
    mass = sum(lower, Fraction(0))
    slope = Fraction(0)
    left = Fraction(0)
    for right, change in sorted(changes.items()):
        next_mass = mass + (right - left) * slope
        if next_mass >= 1:
            level = left + (1 - mass) / slope
            return [min(hi, max(lo, scale * level)) for lo, hi, scale in zip(lower, upper, scales, strict=True)]
        left, mass, slope = right, next_mass, slope + change
    raise AssertionError("A non-fixed probability box must reach mass one.")
