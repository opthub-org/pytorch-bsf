"""Exact robust count budgets for interval supports with a one-row improvement."""

from collections.abc import Sequence
from fractions import Fraction


def _minimum_interval_robust_counts(
    profiles: Sequence[Sequence[Fraction]], floors: Sequence[int], target: Fraction
) -> tuple[int, ...] | None:
    """Return minimum counts when every binding profile is hit by one extra row."""
    intervals = []
    for costs in profiles:
        gap = sum(cost / floor for cost, floor in zip(costs, floors, strict=True)) - target
        if gap <= 0:
            continue
        support = [i for i, cost in enumerate(costs) if cost]
        left, right = support[0], support[-1]
        if len(support) != right - left + 1:
            return None
        if any(costs[i] / (floors[i] * (floors[i] + 1)) < gap for i in support):
            return None
        intervals.append((right, left))

    chosen = set()
    previous = -1
    for right, left in sorted(intervals):
        if previous < left:
            chosen.add(right)
            previous = right
    return tuple(floor + (i in chosen) for i, floor in enumerate(floors))
