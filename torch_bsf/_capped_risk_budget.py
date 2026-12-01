"""Invert the optimal finite risk with at most two distinct counts."""

from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import accumulate
from math import ceil, gcd

from torch_bsf._finite_budget import _minimum_count_budget
from torch_bsf._finite_counts import _minimum_two_count_allocation
from torch_bsf._large_finite_counts import _root_sum_square_ceiling_bounds

_TWO_COUNT_TARGET_WORK_LIMIT = 1 << 20


def _first_sufficient_index(lower: int, upper: int, sufficient: Callable[[int], bool]) -> int:
    while lower < upper:
        middle = (lower + upper) // 2
        if sufficient(middle):
            upper = middle
        else:
            lower = middle + 1
    return lower


def _residue_lower_bounds(
    prefix: Sequence[Fraction], target: Fraction, floor_budget: int, ceiling: int
) -> list[tuple[int, int]]:
    size = len(prefix) - 1
    total_cost = prefix[-1]
    # In a fixed group size, the best relaxed split is at an extreme of the
    # coefficient sum, by concavity. The complement accounts for the other extreme.
    lower_by_divisor = {size: ceil(size * total_cost / target)}
    for split in range(1, size):
        left = split * prefix[split]
        right = (size - split) * (total_cost - prefix[split])
        divisor = gcd(size, split)
        lower, _ = _root_sum_square_ceiling_bounds((left, right), target)
        incumbent = lower_by_divisor.get(divisor)
        if incumbent is None or lower < incumbent:
            lower_by_divisor[divisor] = lower

    residue_bounds = [ceiling] * size
    for divisor, bound in lower_by_divisor.items():
        for residue in range(0, size, divisor):
            residue_bounds[residue] = min(residue_bounds[residue], bound)
    candidates = []
    for residue, bound in enumerate(residue_bounds):
        lower = max(floor_budget, bound)
        candidates.append((lower + (residue - lower) % size, residue))
    return sorted(candidates)


def _first_residue_budget(size: int, residue: int, lower: int, best: int, meets_target: Callable[[int], bool]) -> int:
    first = (lower - residue) // size
    upper = (best - 1 - residue) // size

    def sufficient(index: int) -> bool:
        return meets_target(size * index + residue)

    for index in range(first, min(first + 2, upper + 1)):
        if sufficient(index):
            return size * index + residue
    if first + 2 <= upper and sufficient(upper):
        index = _first_sufficient_index(first + 2, upper, sufficient)
        return size * index + residue
    return best


def _minimum_two_count_risk_budget(
    coefficients: Sequence[Fraction], floors: Sequence[int], target: Fraction, unrestricted: int
) -> int:
    """Return the least feasible total meeting the target with at most two counts."""
    size = len(floors)
    floor_counts = Counter(floors)
    floor_budget = max(unrestricted, _minimum_count_budget(floor_counts, 2))
    prefix = list(accumulate(sorted(coefficients), initial=Fraction(0)))
    total_cost = prefix[-1]
    if not total_cost:
        return floor_budget
    best = size * max(max(floors), ceil(total_cost / target))
    floor_levels = sorted(floor_counts)
    remaining_work = _TWO_COUNT_TARGET_WORK_LIMIT

    def meets_target(budget: int) -> bool:
        nonlocal remaining_work
        # The fixed-budget solver inspects group sizes at every eligible floor.
        eligible = bisect_right(floor_levels, budget // size)
        remaining_work -= size * max(1, eligible)
        if remaining_work < 0:
            raise ValueError("the two-count target risk search exceeds the finite allocation work limit.")
        counts = _minimum_two_count_allocation(coefficients, floors, budget)
        return counts is not None and sum(cost / count for cost, count in zip(coefficients, counts, strict=True)) <= target

    for lower, residue in _residue_lower_bounds(prefix, target, floor_budget, best):
        if lower >= best:
            break
        best = _first_residue_budget(size, residue, lower, best, meets_target)
    return best
