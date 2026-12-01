"""Bracket the least target-risk budget with an arbitrary count limit."""

from collections import Counter
from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import accumulate, combinations, pairwise
from math import ceil

from torch_bsf._large_finite_counts import _compare_root_sum, _root_sum_square_ceiling_bounds, _WindowSearchLimit

_GROUPED_TARGET_WORK_LIMIT = 1 << 17
_Group = tuple[int, Fraction, int]


def _ordered_partitions(floors: Sequence[int], costs: Sequence[Fraction], limit: int) -> Iterator[tuple[_Group, ...]]:
    prefix = list(accumulate(costs, initial=Fraction(0)))
    size = len(floors)
    for groups in range(1, limit + 1):
        for cuts in combinations(range(1, size), groups - 1):
            yield tuple(
                (right - left, prefix[right] - prefix[left], floors[right - 1]) for left, right in pairwise((0, *cuts, size))
            )


def _unordered_partitions(floors: Sequence[int], costs: Sequence[Fraction], limit: int) -> Iterator[tuple[_Group, ...]]:
    size = len(floors)
    # Even the two-block partitions alone number 2**(size-1) - 1.
    if size > _GROUPED_TARGET_WORK_LIMIT.bit_length() + 1:
        raise _WindowSearchLimit
    groups: list[_Group] = []

    def extend(face: int) -> Iterator[tuple[_Group, ...]]:
        if face == size:
            yield tuple(groups)
            return
        floor, cost = floors[face], costs[face]
        for i in range(len(groups)):
            current = groups[i]
            count, accumulated, _ = current
            groups[i] = (count + 1, accumulated + cost, floor)
            yield from extend(face + 1)
            groups[i] = current
        if len(groups) < limit:
            groups.append((1, cost, floor))
            yield from extend(face + 1)
            groups.pop()

    yield from extend(0)


def _group_budget_window(groups: tuple[_Group, ...], target: Fraction) -> tuple[int, int]:
    reserved = sum(size * floor for size, _, floor in groups)
    inactive_rows = reserved
    remaining_target = target - sum(cost / floor for _, cost, floor in groups)
    if remaining_target >= 0:
        return reserved, reserved

    ordered = sorted((group for group in groups if group[1]), key=lambda g: g[0] * g[2] ** 2 / g[1])
    radicands: Counter[Fraction] = Counter()

    def terms() -> tuple[Fraction, ...]:
        return tuple(value * count**2 for value, count in radicands.items())

    active_faces = 0
    for size, cost, floor in ordered:
        if remaining_target > 0 and _compare_root_sum(terms(), remaining_target**2 * size * floor**2 / cost) <= 0:
            break
        active_faces += size
        inactive_rows -= size * floor
        remaining_target += cost / floor
        radicands[size * cost] += 1

    lower, upper = _root_sum_square_ceiling_bounds(terms(), remaining_target)
    return max(reserved + 1, inactive_rows + lower), inactive_rows + upper + active_faces - 1


def _grouped_target_budget_window(
    costs: list[Fraction], floors: list[int], target: Fraction, limit: int, unrestricted: int
) -> tuple[int, int]:
    """Bound the optimum by weighted active floor rounding across partitions."""
    sorted_floors, sorted_costs = zip(*sorted(zip(floors, costs, strict=True)), strict=True)
    aligned = all(left <= right for left, right in pairwise(sorted_costs))
    partitions = _ordered_partitions if aligned else _unordered_partitions
    lower = upper = len(floors) * max(max(floors), ceil(sum(costs, Fraction(0)) / target))
    work = _GROUPED_TARGET_WORK_LIMIT
    for groups in partitions(sorted_floors, sorted_costs, limit):
        work -= len(groups)
        if work < 0:
            raise _WindowSearchLimit
        start, stop = _group_budget_window(groups, target)
        lower, upper = min(lower, start), min(upper, stop)
        if upper == unrestricted:
            return upper, upper
    return max(lower, unrestricted), upper
