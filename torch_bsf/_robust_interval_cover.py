"""Exact robust count budgets for interval supports with a one-row improvement."""

from collections.abc import Callable, Sequence
from fractions import Fraction

from torch_bsf._robust_risk_budget import _SparseProfile


def _one_row_hits(costs: _SparseProfile, floors: Sequence[int], target: Fraction) -> bool:
    gap = sum(cost / floors[i] for i, cost in costs) - target
    return all(cost / (floors[i] * (floors[i] + 1)) >= gap for i, cost in costs)


def _minimum_interval_robust_counts(
    profiles: Sequence[_SparseProfile],
    floors: Sequence[int],
    target: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, ...] | None:
    """Return minimum counts when every binding profile is hit by one extra row."""
    spend = charge or (lambda _: None)
    intervals = []
    for costs in profiles:
        spend(len(costs))
        left, right = costs[0][0], costs[-1][0]
        if len(costs) != right - left + 1:
            return None
        if not _one_row_hits(costs, floors, target):
            return None
        intervals.append((right, left))

    size = len(intervals)
    spend(len(floors) + size * (1 + (size - 1).bit_length()))
    chosen = set()
    previous = -1
    for right, left in sorted(intervals):
        if previous < left:
            chosen.add(right)
            previous = right
    return tuple(floor + (i in chosen) for i, floor in enumerate(floors))
