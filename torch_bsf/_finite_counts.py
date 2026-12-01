"""Exact finite allocations with at most two different per-face counts."""

from collections.abc import Sequence
from fractions import Fraction
from heapq import merge
from itertools import groupby
from math import gcd, isqrt, lcm


def _stationary_floor(budget: int, low: int, radicand: Fraction) -> int:
    """Round the stationary point down using integer square roots."""
    divisor = low**2 - radicand
    if not divisor:
        return budget // (2 * low)
    rational = budget * low / divisor
    radical = -budget / divisor
    denominator = lcm(rational.denominator, radical.denominator)
    scaled_radical = (radical * denominator) ** 2 * radicand
    root = isqrt(scaled_radical.numerator // scaled_radical.denominator)
    signed = root if radical > 0 else -root - (root**2 != scaled_radical)
    return (int(rational * denominator) + signed) // denominator


def _count_progressions(size: int, budget: int) -> list[tuple[int, int] | None]:
    """Solve the count congruence for each possible smaller group's size."""
    progressions: list[tuple[int, int] | None] = []
    for small_faces in range(1, size):
        large_faces = size - small_faces
        divisor = gcd(small_faces, large_faces)
        if budget % divisor:
            progressions.append(None)
        else:
            period = large_faces // divisor
            inverse = pow(small_faces // divisor, -1, period)
            progressions.append((period, (budget // divisor * inverse) % period))
    return progressions


def _stationary_neighbors(
    budget: int, small_faces: int, large_faces: int, costs: tuple[Fraction, Fraction], limits: tuple[int, int, int]
) -> tuple[int, ...]:
    """Return the feasible counts adjacent to the continuous minimizer."""
    small_cost, large_cost = costs
    first, last, period = limits
    if not small_cost:
        return (first,)
    if not large_cost:
        return (last,)
    station = _stationary_floor(budget, small_faces, small_faces * large_faces * large_cost / small_cost)
    before = station - (station - first) % period
    return max(first, min(last, before)), max(first, min(last, before + period))


def _minimum_two_count_allocation(coefficients: Sequence[Fraction], minima: Sequence[int], budget: int) -> list[int] | None:
    """Minimize the finite objective for validated coefficients and floors."""
    size = len(minima)

    total = sum(coefficients, Fraction(0))
    tallest = max(minima)
    equal, remainder = divmod(budget, size)
    best_risk = total / equal if not remainder and equal >= tallest else None
    winner: tuple[int, int, int, int] | None = None
    progressions = _count_progressions(size, budget)

    ordered = sorted(range(size), key=minima.__getitem__)
    by_floor = {minimum: list(faces) for minimum, faces in groupby(ordered, key=minima.__getitem__) if minimum <= equal}
    floors = list(by_floor)
    eligible: list[tuple[Fraction, int]] = []
    for threshold, following in zip(floors, [*floors[1:], equal], strict=True):
        incoming = sorted((coefficients[face], face) for face in by_floor[threshold])
        eligible = list(merge(eligible, incoming)) if eligible else incoming
        small_cost = Fraction(0)
        for small_faces, ((coefficient, _), progression) in enumerate(zip(eligible, progressions, strict=False), start=1):
            small_cost += coefficient
            if progression is None:
                continue
            period, residue = progression
            large_faces = size - small_faces
            upper = min(following, equal, (budget - large_faces * tallest) // small_faces)
            first = threshold + (residue - threshold) % period
            last = upper - (upper - residue) % period
            if first > last:
                continue
            large_cost = total - small_cost
            for small in _stationary_neighbors(
                budget, small_faces, large_faces, (small_cost, large_cost), (first, last, period)
            ):
                large = (budget - small_faces * small) // large_faces
                risk = small_cost / small + large_cost / large
                if best_risk is None or risk < best_risk:
                    best_risk = risk
                    winner = threshold, small_faces, small, large

    if winner is None:
        return None if best_risk is None else [equal] * size
    threshold, small_faces, small, large = winner
    cheapest = sorted((coefficients[i], i) for i, minimum in enumerate(minima) if minimum <= threshold)
    counts = [large] * size
    for _, i in cheapest[:small_faces]:
        counts[i] = small
    return counts
