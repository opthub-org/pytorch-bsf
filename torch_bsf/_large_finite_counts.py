"""Exact count-limited allocation when the budget makes the floors inactive."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import accumulate, combinations, pairwise
from math import ceil, gcd, isqrt

_LARGE_COUNT_WORK_LIMIT = 1 << 18
_MAX_ROOT_PRECISION = 4096


class _WindowSearchLimit(ArithmeticError):
    """The count windows or radical comparisons exceed the search budget."""


@dataclass(slots=True)
class _Work:
    remaining: int

    def spend(self, operations: int) -> None:
        self.remaining -= operations
        if self.remaining < 0:
            raise _WindowSearchLimit


def _rational_root_sum(ratios: tuple[Fraction, ...]) -> Fraction | None:
    """Return a rational sum if all terms belong to the rational square class."""
    total = Fraction(0)
    for ratio in ratios:
        num, den = isqrt(ratio.numerator), isqrt(ratio.denominator)
        if num * num != ratio.numerator or den * den != ratio.denominator:
            return None
        total += Fraction(num, den)
    return total


def _compare_two_roots(first: Fraction, second: Fraction, target: Fraction) -> int:
    remainder = target - first - second
    if remainder < 0:
        return 1
    product = 4 * first * second
    return (product > remainder**2) - (product < remainder**2)


def _compare_root_sum(terms: tuple[Fraction, ...], target: Fraction, *, charge: Callable[[int], None] | None = None) -> int:
    """Compare a sum of positive roots with a single nonnegative root."""
    spend = charge or (lambda _: None)
    spend(max(1, len(terms)))
    if len(terms) == 1:
        return (terms[0] > target) - (terms[0] < target)
    if len(terms) == 2:
        return _compare_two_roots(terms[0], terms[1], target)
    if not target:
        return 1
    ratios = tuple(term / target for term in terms)
    bits = min(32, _MAX_ROOT_PRECISION)
    while True:
        spend(len(ratios))
        scale = 1 << bits
        low = sum(isqrt((r.numerator << (2 * bits)) // r.denominator) for r in ratios)
        if low > scale:
            return 1
        if low + len(ratios) <= scale:
            return -1
        if bits == min(32, _MAX_ROOT_PRECISION):
            # A positive sum with a nonrational square class cannot equal 1.
            spend(len(ratios))
            exact = _rational_root_sum(ratios)
            if exact is not None:
                return (exact > 1) - (exact < 1)
        if bits == _MAX_ROOT_PRECISION:
            raise _WindowSearchLimit
        bits = min(bits * 2, _MAX_ROOT_PRECISION)


def _root_sum_square_ceiling_bounds(terms: tuple[Fraction, ...], target: Fraction) -> tuple[int, int]:
    """Enclose the ceiling of the squared root sum divided by the target."""
    if len(terms) == 1:
        budget = ceil(terms[0] / target)
        return budget, budget
    if len(terms) == 2:
        first, second = terms
        center = (first + second) / target
        square = 4 * first * second / target**2
        floor_root = isqrt(square.numerator // square.denominator)
        candidate = ceil(center) + floor_root + (floor_root**2 != square)
        difference = candidate - 1 - center
        budget = candidate - (difference >= 0 and difference**2 >= square)
        return budget, budget

    largest = max(terms)
    ratios = tuple(term / largest for term in terms)
    target /= largest
    maximum = ceil(len(terms) * sum(ratios, Fraction(0)) / target)
    # This enclosure needs absolute row precision, and only one pass over
    # the terms. A relative precision cap would widen the interval for tiny targets.
    bits = max(32, maximum.bit_length() + len(ratios).bit_length() + 4)
    low = sum(isqrt((ratio.numerator << (2 * bits)) // ratio.denominator) for ratio in ratios)
    scale = (1 << (2 * bits)) * target
    return ceil(low**2 / scale), min(maximum, ceil((low + len(ratios)) ** 2 / scale))


def _last_true(lower: int, upper: int, feasible: Callable[[int], bool]) -> int:
    """Find the last true point in a true-to-false search interval."""
    while lower + 1 < upper:
        middle = (lower + upper) // 2
        if feasible(middle):
            lower = middle
        else:
            upper = middle
    return lower


def _balance_rounding(counts: list[int], sizes: tuple[int, ...], budget: int) -> None:
    """Repair the weighted total by a shortest path in a cyclic residue group."""
    divisor = gcd(*sizes)
    remainder = (budget - sum(count * size for count, size in zip(counts, sizes, strict=True))) // divisor
    normalized = tuple(size // divisor for size in sizes)
    modulus = normalized[0]
    target = remainder % modulus
    parent = {0: (0, 0)}
    queue = deque([0])
    while target not in parent:
        residue = queue.popleft()
        for index, step in enumerate(normalized[1:], start=1):
            update = (residue + step) % modulus
            if update not in parent:
                parent[update] = residue, index
                queue.append(update)
    while target:
        target, index = parent[target]
        counts[index] += 1
        remainder -= normalized[index]
    counts[0] += remainder // modulus


def _group_reference(
    sizes: tuple[int, ...],
    costs: tuple[Fraction, ...],
    terms: tuple[Fraction, ...],
    budget: int,
) -> list[int]:
    """Round each relaxed count down and repair the budget."""
    counts = []
    for size, cost in zip(sizes, costs, strict=True):
        numerator = budget**2 * cost / size

        def under_ideal(count: int, numerator: Fraction = numerator) -> bool:
            return _compare_root_sum(terms, numerator / count**2) <= 0

        counts.append(_last_true(0, budget // size + 1, under_ideal))
    _balance_rounding(counts, sizes, budget)
    return counts


def _group_windows(
    sizes: tuple[int, ...],
    costs: tuple[Fraction, ...],
    terms: tuple[Fraction, ...],
    reference: list[int],
    floor: int,
    budget: int,
) -> list[tuple[int, int]]:
    """Exclude counts with a relaxed lower bound above the reference risk."""
    upper_risk = sum((cost / count for cost, count in zip(costs, reference, strict=True)), Fraction(0))
    total_faces = sum(sizes)
    windows = []
    for i, (size, cost, center) in enumerate(zip(sizes, costs, reference, strict=True)):
        other = terms[:i] + terms[i + 1 :]

        def competitive(count: int, cost: Fraction = cost, size: int = size, other: tuple[Fraction, ...] = other) -> bool:
            allowance = (upper_risk - cost / count) * (budget - size * count)
            return allowance >= 0 and _compare_root_sum(other, allowance) <= 0

        low = -_last_true(-center, 1 - floor, lambda count: competitive(-count))
        high = _last_true(center, (budget - (total_faces - size) * floor) // size + 1, competitive)
        windows.append((low, high))
    return windows


def _best_window_allocation(
    sizes: tuple[int, ...],
    costs: tuple[Fraction, ...],
    windows: list[tuple[int, int]],
    budget: int,
    work: _Work,
) -> tuple[Fraction, tuple[int, ...]]:
    slack = budget - sum(size * low for size, (low, _) in zip(sizes, windows, strict=True))
    previous: dict[int, tuple[Fraction, tuple[int, ...]]] = {0: (Fraction(0), ())}
    for size, cost, (low, high) in zip(sizes, costs, windows, strict=True):
        work.spend((high - low + 1) * len(previous))
        row: dict[int, tuple[Fraction, tuple[int, ...]]] = {}
        for count in range(low, high + 1):
            contribution = size * (count - low)
            cost_here = cost / count
            for spent, (partial, counts) in previous.items():
                new_spent = spent + contribution
                if new_spent <= slack:
                    risk = partial + cost_here
                    incumbent = row.get(new_spent)
                    if incumbent is None or risk < incumbent[0]:
                        row[new_spent] = risk, (*counts, count)
        previous = row
    return previous[slack]


def _least_zero_counts(groups: list[tuple[int, int]], divisor: int, budget: int, work: _Work) -> tuple[int, ...] | None:
    """Find the least feasible zero-group counts by shortest residue paths."""
    baseline = sum(size * floor for size, floor in groups)
    target = (budget - baseline) % divisor
    if not target:
        return tuple(floor for _, floor in groups)
    if not groups:
        return None
    steps = {size: index for index, (size, _) in enumerate(groups)}
    work.spend(divisor * len(steps))
    distances = {0: 0}
    parent: dict[int, tuple[int, int]] = {}
    queue = [(0, 0)]
    while queue:
        cost, residue = heappop(queue)
        if residue == target:
            counts = [floor for _, floor in groups]
            while residue:
                residue, index = parent[residue]
                counts[index] += 1
            return tuple(counts)
        if distances[residue] != cost:
            continue
        for step, index in steps.items():
            update = (residue + step) % divisor
            candidate = cost + step
            incumbent = distances.get(update)
            if incumbent is None or candidate < incumbent:
                distances[update] = candidate
                parent[update] = residue, index
                heappush(queue, (candidate, update))
    return None


def _balanced_count_allocation(coefficients: Sequence[Fraction], minima: Sequence[int], budget: int) -> list[int] | None:
    """Return the equal-risk optimum if all floors allow balanced counts."""
    equal, remainder = divmod(budget, len(minima))
    first = coefficients[0]
    if equal < max(minima) or any(cost != first for cost in coefficients):
        return None
    return [equal + 1] * remainder + [equal] * (len(minima) - remainder)


def _minimum_large_budget_count_allocation(
    coefficients: Sequence[Fraction],
    minima: Sequence[int],
    budget: int,
    max_distinct_counts: int,
) -> list[int] | None:
    """Try exact count windows when positive-risk counts exceed the individual floors."""
    size = len(minima)
    floor = max(minima)
    minimum_coefficient = min(coefficients)
    maximum_coefficient = max(coefficients)
    if minimum_coefficient < 0:
        return None
    if minimum_coefficient == maximum_coefficient:
        balanced = _balanced_count_allocation(coefficients, minima, budget)
        if balanced is not None:
            return balanced
    if not maximum_coefficient:
        return None
    ratio = sum(coefficients, Fraction(0)) / min(cost for cost in coefficients if cost)
    rounding_budget = ceil((floor + size + 1) * ratio)
    if not minimum_coefficient:
        error = size + 1
        rounding_budget = size * floor + size**2 + ceil(size * ratio * max(floor + error, 2 * size * error**2))
    threshold = max(size * max(floor, 1 + int((floor - 1) * ratio)), rounding_budget)
    if budget < threshold:
        return None
    budget = int(budget)
    limit = min(max_distinct_counts, size)
    work = _Work(_LARGE_COUNT_WORK_LIMIT)
    try:
        return _search_partitions(coefficients, minima, floor, limit, budget, work)
    except _WindowSearchLimit:
        return None


def _search_partitions(
    coefficients: Sequence[Fraction], minima: Sequence[int], floor: int, limit: int, budget: int, work: _Work
) -> list[int]:
    size = len(coefficients)
    work.spend(size)
    equal, residue = divmod(budget, size)
    face_order = sorted(range(size), key=lambda i: (coefficients[i], minima[i]))
    prefix = list(accumulate((coefficients[i] for i in face_order), initial=Fraction(0)))
    best = (prefix[-1] / equal, (equal,) * size) if not residue else None
    for groups in range(2, limit + 1):
        for cuts in combinations(range(1, size), groups - 1):
            work.spend(groups)
            blocks = tuple(pairwise((0, *cuts, size)))
            sizes = tuple(end - start for start, end in blocks)
            costs = tuple(prefix[end] - prefix[start] for start, end in blocks)
            zero_groups = sum(not cost for cost in costs)
            zero = [(sizes[i], minima[face_order[blocks[i][1] - 1]]) for i in range(zero_groups)]
            positive_sizes, positive_costs = sizes[zero_groups:], costs[zero_groups:]
            zero_counts = _least_zero_counts(zero, gcd(*positive_sizes), budget, work)
            if zero_counts is None:
                continue
            available = budget - sum(count * m for count, (m, _) in zip(zero_counts, zero, strict=True))
            terms = tuple(m * cost for m, cost in zip(positive_sizes, positive_costs, strict=True))
            if best is not None and _compare_root_sum(terms, available * best[0]) >= 0:
                continue
            risk, positive_counts = _solve_positive_groups(positive_sizes, positive_costs, terms, floor, available, work)
            if best is None or risk < best[0]:
                counts = zero_counts + positive_counts
                best = risk, tuple(count for count, m in zip(counts, sizes, strict=True) for _ in range(m))
    assert best is not None
    result = [0] * size
    for i, count in zip(face_order, best[1], strict=True):
        result[i] = count
    return result


def _solve_positive_groups(
    sizes: tuple[int, ...],
    costs: tuple[Fraction, ...],
    terms: tuple[Fraction, ...],
    floor: int,
    budget: int,
    work: _Work,
) -> tuple[Fraction, tuple[int, ...]]:
    if len(sizes) == 1:
        count = budget // sizes[0]
        return costs[0] / count, (count,)
    work.spend(3 * len(sizes) * budget.bit_length())
    reference = _group_reference(sizes, costs, terms, budget)
    windows = _group_windows(sizes, costs, terms, reference, floor, budget)
    return _best_window_allocation(sizes, costs, windows, budget, work)
