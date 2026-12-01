"""Exact eventual budget feasibility via minima in each residue class."""

from bisect import bisect_right
from collections.abc import Mapping
from itertools import repeat
from math import gcd

from torch_bsf._finite_budget import _guaranteed_count_budget, _minimum_count_budget

_MAX_THRESHOLD_SEARCH_WORK = 5_000_000
_WORK_LIMIT_MESSAGE = "exact count-budget threshold exceeds the search work limit; use guaranteed_skeleton_count_budget."


def _expanded_floors(floor_counts: Mapping[int, int]) -> list[int]:
    return [floor for floor, multiplicity in sorted(floor_counts.items()) for floor in repeat(floor, multiplicity)]


def _two_count_threshold(floors: list[int], sufficient: int) -> int:
    """Minimize the piecewise-affine two-count total in each residue."""
    size = len(floors)
    maximum = floors[-1]
    residue_minima = [sufficient + (r - sufficient) % size for r in range(size)]
    for smaller, lower_floor in enumerate(floors[:-1], start=1):
        larger = size - smaller
        period = size // gcd(size, larger)
        kink = maximum - lower_floor
        for first_gap in range(1, period + 1):
            residue = (larger * first_gap) % size
            gap = first_gap + max(0, (kink - first_gap) // period) * period
            lower = max(lower_floor, maximum - gap)
            total = size * lower + larger * gap
            if gap < kink:
                total = min(total, size * lower_floor + larger * (gap + period))
            if total < residue_minima[residue]:
                residue_minima[residue] = total
    return max(residue_minima) - size + 1


def _candidate_count_ranges(floors: list[int], width: int, ceiling: int) -> list[tuple[int, int]]:
    """Represent the union of candidate intervals by disjoint half-open ranges."""
    ranges = []
    stop = 0
    for floor in floors:
        start = max(floor, stop)
        stop = min(floor + width, ceiling + 1)
        if start >= stop:
            break
        ranges.append((start, stop))
    return ranges


def _include_count(allocations: list[list[list[int | None]]], count: int, eligible: int) -> None:
    """Append this count on an eligible final interval of each prefix."""
    size = len(allocations[0]) - 1
    for groups in range(min(eligible, len(allocations) - 1), 0, -1):
        shifted_best: list[int | None] = [None] * size
        previous, row = allocations[groups - 1], allocations[groups]
        for end in range(groups, eligible + 1):
            start_charge = (end - 1) * count
            for residue, cost in enumerate(previous[end - 1]):
                if cost is None:
                    continue
                shifted_residue = (residue - start_charge) % size
                shifted_cost = cost - start_charge
                incumbent = shifted_best[shifted_residue]
                if incumbent is None or shifted_cost < incumbent:
                    shifted_best[shifted_residue] = shifted_cost

            end_charge = end * count
            for shifted_residue, minimum in enumerate(shifted_best):
                if minimum is None:
                    continue
                residue = (shifted_residue + end_charge) % size
                cost = minimum + end_charge
                incumbent = row[end][residue]
                if incumbent is None or cost < incumbent:
                    row[end][residue] = cost


def _general_threshold(floor_counts: Mapping[int, int], limit: int, sufficient: int) -> int:
    size = sum(floor_counts.values())
    floors = sorted(floor_counts)
    floor_total = sum(floor * multiplicity for floor, multiplicity in floor_counts.items())
    ceiling = sufficient + size - 1 - (floor_total - floors[-1])
    ranges = _candidate_count_ranges(floors, limit * size, ceiling)
    if sum(stop - start for start, stop in ranges) * limit * size * size > _MAX_THRESHOLD_SEARCH_WORK:
        raise ValueError(_WORK_LIMIT_MESSAGE)
    expanded = _expanded_floors(floor_counts)
    allocations: list[list[list[int | None]]] = [[[None] * size for _ in range(size + 1)] for _ in range(limit + 1)]
    allocations[0][0][0] = 0
    for start, stop in ranges:
        for count in range(start, stop):
            _include_count(allocations, count, bisect_right(expanded, count))
    residue_minima = (
        min(cost for layer in allocations if (cost := layer[size][residue]) is not None) for residue in range(size)
    )
    return max(residue_minima) - size + 1


def _exact_count_budget_threshold(floor_counts: Mapping[int, int], limit: int) -> int | None:
    sufficient = _guaranteed_count_budget(floor_counts, limit)
    if sufficient is None or sufficient == _minimum_count_budget(floor_counts, limit):
        return sufficient
    if limit == 2:
        size = sum(floor_counts.values())
        if size * size > _MAX_THRESHOLD_SEARCH_WORK:
            raise ValueError(_WORK_LIMIT_MESSAGE)
        return _two_count_threshold(_expanded_floors(floor_counts), sufficient)
    return _general_threshold(floor_counts, limit, sufficient)
