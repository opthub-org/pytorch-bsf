"""Exact finite allocation when risk coefficients and floors are ordered together."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate, pairwise

from torch_bsf._arbitrary_finite_counts import _CountAllocationWorkLimit, _minimum_arbitrary_count_allocation
from torch_bsf._large_finite_counts import _minimum_large_budget_count_allocation


@dataclass(frozen=True, slots=True)
class _Interval:
    start: int
    stop: int
    count: int
    previous: "_Interval | None"


_Layer = list[dict[tuple[int, int], tuple[Fraction, _Interval | None]]]
_ORDERED_COUNT_WORK_LIMIT = 1 << 18


def _next_group_layer(
    previous: _Layer,
    levels: Sequence[int],
    floors: Sequence[int],
    floor_sums: Sequence[int],
    risk_sums: Sequence[Fraction],
    slack: int,
) -> _Layer:
    """Sweep floor-relative budgets for one more distinct count."""
    layer: _Layer = [{}]
    for r, count in enumerate(levels):
        costs = layer[-1].copy()
        starts: dict[int, tuple[Fraction, int, _Interval | None]] = {}
        for start, floor in enumerate(floors):
            if floor > count:
                break
            stop = start + 1
            prefix_shift = floor_sums[start] - start * count
            end_shift = floor_sums[stop] - stop * count
            prefix_risk = risk_sums[start] / count
            end_risk = risk_sums[stop] / count
            for used in range(slack + 1):
                prefix = previous[r].get((start, used))
                if prefix is None:
                    continue
                key = used + prefix_shift
                value = prefix[0] - prefix_risk
                known = starts.get(key)
                if known is None or value < known[0]:
                    starts[key] = value, start, prefix[1]
            for used in range(slack + 1):
                key = used + end_shift
                candidate = starts.get(key)
                if candidate is None:
                    continue
                adjusted, first, path = candidate
                value = adjusted + end_risk
                best = costs.get((stop, used))
                if best is None or value < best[0]:
                    costs[(stop, used)] = value, _Interval(first, stop, count, path)
        layer.append(costs)
    return layer


def _minimum_ordered_count_allocation(
    coefficients: Sequence[Fraction], minima: Sequence[int], budget: int, max_distinct_counts: int
) -> list[int] | None:
    """Use the ordered-floor solver when applicable and otherwise sweep reusable counts."""
    size = len(minima)
    ordered = sorted(zip(coefficients, minima, range(size), strict=True))
    floors = [floor for _, floor, _ in ordered]
    if any(a > b for a, b in pairwise(floors)):
        return _minimum_without_floor_order(coefficients, minima, budget, max_distinct_counts)
    floor_sums = list(accumulate(floors, initial=0))
    slack = budget - floor_sums[-1]
    width = slack + 1
    # The union of equal-width level intervals adds at most one width per new floor.
    level_count = width + sum(min(width, right - left) for left, right in pairwise(floors))
    max_groups = min(max_distinct_counts, size, level_count)
    if max_groups * size * level_count * width > _ORDERED_COUNT_WORK_LIMIT:
        return _minimum_without_floor_order(coefficients, minima, budget, max_distinct_counts)
    risk_sums = list(accumulate((coefficient for coefficient, _, _ in ordered), initial=Fraction(0)))
    levels = sorted({count for floor in floors for count in range(floor, floor + width)})
    layer: _Layer = [{(0, 0): (Fraction(0), None)}] * (len(levels) + 1)
    best: tuple[Fraction, _Interval | None] | None = None
    for _ in range(max_groups):
        layer = _next_group_layer(layer, levels, floors, floor_sums, risk_sums, slack)
        candidate = layer[-1].get((size, slack))
        if candidate is not None and (best is None or candidate[0] < best[0]):
            best = candidate
    if best is None:
        return None
    path = best[1]
    counts = [0] * size
    while path is not None:
        for face in range(path.start, path.stop):
            counts[ordered[face][2]] = path.count
        path = path.previous
    return counts


def _minimum_without_floor_order(
    coefficients: Sequence[Fraction], minima: Sequence[int], budget: int, max_distinct_counts: int
) -> list[int] | None:
    try:
        return _minimum_arbitrary_count_allocation(coefficients, minima, budget, max_distinct_counts)
    except _CountAllocationWorkLimit:
        counts = _minimum_large_budget_count_allocation(coefficients, minima, budget, max_distinct_counts)
        if counts is None:
            raise
        return counts
