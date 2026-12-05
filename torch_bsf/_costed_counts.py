"""Exact separable allocation when the integer price depends on the site."""

from fractions import Fraction
from math import ceil, floor, gcd, isqrt


def _reference_counts(costs: tuple[int, ...], coefficients: list[Fraction], budget: int) -> list[Fraction]:
    ratios = [coefficient / cost for coefficient, cost in zip(coefficients, costs, strict=True)]
    largest = max(ratios)
    denominator = 1 << (2 * (sum(costs) + 1) * budget).bit_length()
    # This precision keeps the exact piecewise-linear solution within one reading of the continuous optimum.
    weights = [Fraction(isqrt((ratio / largest * denominator**2) // 1), denominator) for ratio in ratios]
    active = list(range(len(costs)))
    counts = [Fraction(1)] * len(costs)
    remaining = budget
    while active:
        scale = remaining / sum((costs[i] * weights[i] for i in active), Fraction(0))
        survivors = [i for i in active if scale * weights[i] >= 1]
        if len(survivors) == len(active):
            for i in active:
                counts[i] = scale * weights[i]
            break
        remaining -= sum(costs[i] for i in active) - sum(costs[i] for i in survivors)
        active = survivors
    return counts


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


def minimum_cost_counts(coefficients: list[Fraction], costs: tuple[int, ...], budget: int) -> tuple[int, ...]:
    """Minimize the sum of the coefficients divided by the positive integer counts."""
    divisor = gcd(*costs)
    costs = tuple(cost // divisor for cost in costs)
    budget //= divisor
    reference = _reference_counts(costs, coefficients, budget)
    window = sum(costs) + 1
    lower = [max(1, ceil(count - window)) for count in reference]
    upper = [floor(count + window) for count in reference]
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
