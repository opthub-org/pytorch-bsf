"""Exact separable allocation when the integer price depends on the site."""

from collections import defaultdict
from fractions import Fraction
from math import ceil, floor, gcd, isqrt


def _reference_counts(
    costs: tuple[int, ...],
    coefficients: list[Fraction],
    budget: int,
    minimum: list[int],
    maximum: tuple[int | None, ...],
) -> list[Fraction]:
    ratios = [coefficient / cost for coefficient, cost in zip(coefficients, costs, strict=True)]
    largest = max(ratios)
    precision = (2 * budget + 2).bit_length()
    weights = []
    for ratio in ratios:
        normalized = ratio / largest
        exponent = max(0, normalized.denominator.bit_length() - normalized.numerator.bit_length() + 1)
        denominator = 1 << (precision + (exponent + 1) // 2)
        # The relative square-root error keeps the clipped solution within one reading at every site.
        weights.append(Fraction(isqrt((normalized * denominator**2) // 1), denominator))

    breakpoints: dict[Fraction, Fraction] = defaultdict(Fraction)
    paid, last, slope = Fraction(0), Fraction(0), Fraction(0)
    for cost, weight, low, high in zip(costs, weights, minimum, maximum, strict=True):
        paid += cost * low
        breakpoints[low / weight] += cost * weight
        if high is not None:
            breakpoints[high / weight] -= cost * weight
    for point, change in sorted(breakpoints.items()):
        next_paid = paid + slope * (point - last)
        if next_paid >= budget:
            break
        paid, last, slope = next_paid, point, slope + change

    scale = last + (budget - paid) / slope
    reference = []
    for weight, low, high in zip(weights, minimum, maximum, strict=True):
        count = max(Fraction(low), scale * weight)
        reference.append(count if high is None else min(count, Fraction(high)))
    return reference


def _update_budget_rows(
    previous: list[Fraction], cost: int, coefficient: Fraction, lower: int, upper: int
) -> tuple[list[Fraction], list[int]]:
    current = previous.copy()
    increments = [0] * len(previous)

    def search(residue: int, first_row: int, last_row: int, first_column: int, last_column: int) -> None:
        if first_row > last_row:
            return
        row = (first_row + last_row) // 2
        start = max(first_column, row - (upper - lower))
        stop = min(last_column, row)
        value, column = min(
            (previous[residue + cost * k] + coefficient / (lower + row - k), k) for k in range(start, stop + 1)
        )
        available = residue + cost * row
        current[available] = value
        increments[available] = row - column
        # Convexity makes the smallest minimizing predecessor monotone within each price residue.
        search(residue, first_row, row - 1, first_column, column)
        search(residue, row + 1, last_row, column, last_column)

    for residue in range(min(cost, len(previous))):
        limit = (len(previous) - 1 - residue) // cost
        search(residue, 0, limit, 0, limit)
    return current, increments


def _sparse_budget_counts(
    coefficients: list[Fraction], costs: tuple[int, ...], lower: list[int], upper: list[int], residual: int
) -> tuple[int, ...]:
    frontier: dict[int, tuple[Fraction, tuple[int, ...]]] = {0: (Fraction(0), ())}
    for coefficient, cost, low, high in zip(coefficients, costs, lower, upper, strict=True):
        candidates: dict[int, tuple[Fraction, tuple[int, ...]]] = {}
        for spent, (value, counts) in frontier.items():
            stop = min(high - low, (residual - spent) // cost)
            for extra in range(stop + 1):
                price = spent + extra * cost
                plan = (value + coefficient / (low + extra), (*counts, low + extra))
                if price not in candidates or plan < candidates[price]:
                    candidates[price] = plan
        frontier = {}
        best_value: Fraction | None = None
        for spent, (value, counts) in sorted(candidates.items()):
            if best_value is None or value < best_value:
                frontier[spent] = (value, counts)
                best_value = value
    return min(frontier.values())[1]


def minimum_cost_counts(
    coefficients: list[Fraction],
    costs: tuple[int, ...],
    budget: int,
    minimum: list[int] | None = None,
    maximum: tuple[int | None, ...] | None = None,
) -> tuple[int, ...]:
    """Minimize the sum of the coefficients divided by the positive integer counts."""
    divisor = gcd(*costs)
    costs = tuple(cost // divisor for cost in costs)
    budget //= divisor
    minimum = [1] * len(costs) if minimum is None else minimum
    maximum = (None,) * len(costs) if maximum is None else maximum
    if sum(cost * count for cost, count in zip(costs, minimum, strict=True)) == budget:
        return tuple(minimum)
    finite_caps = tuple(cap for cap in maximum if cap is not None)
    if len(finite_caps) == len(costs) and sum(cost * cap for cost, cap in zip(costs, finite_caps, strict=True)) <= budget:
        return finite_caps

    reference = _reference_counts(costs, coefficients, budget, minimum, maximum)
    window = sum(costs) + 1
    lower = [max(low, ceil(count - window)) for low, count in zip(minimum, reference, strict=True)]
    upper = [
        floor(count + window) if high is None else min(high, floor(count + window))
        for high, count in zip(maximum, reference, strict=True)
    ]
    residual = budget - sum(cost * count for cost, count in zip(costs, lower, strict=True))
    if residual > 2**18:
        return _sparse_budget_counts(coefficients, costs, lower, upper, residual)

    values = [Fraction(0)] * (residual + 1)
    predecessors = []
    for coefficient, cost, low, high in zip(coefficients, costs, lower, upper, strict=True):
        values, increments = _update_budget_rows(values, cost, coefficient, low, high)
        predecessors.append(increments)

    counts = lower.copy()
    available = residual
    for i in reversed(range(len(costs))):
        extra = predecessors[i][available]
        counts[i] += extra
        available -= costs[i] * extra
    return tuple(counts)
