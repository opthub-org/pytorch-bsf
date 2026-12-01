"""Certified bounds from the penalized relaxed grouped allocation."""

from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import accumulate, pairwise
from math import ceil, isqrt

from torch_bsf._large_finite_counts import _WindowSearchLimit

_Radicals = tuple[Fraction, ...]
_Interval = tuple[int, int]
_SegmentWeight = Callable[[int, Fraction, int, Fraction], Fraction]
_PENALTY_COMPARISON_BITS = 1024
_PENALTY_SEGMENT_LIMIT = 1 << 15


def _radical_bounds(terms: Sequence[Fraction], bits: int) -> tuple[int, int]:
    lower = upper = 0
    for term in terms:
        numerator = term.numerator << (2 * bits)
        root = isqrt(numerator // term.denominator)
        lower += root
        upper += root + (root**2 * term.denominator != numerator)
    return lower, upper


def _ceil_root_sum_upper(terms: Sequence[Fraction]) -> int:
    """Round a certified upper enclosure of a sum of positive roots."""
    rational = Fraction(0)
    irrational = []
    for term in terms:
        root = _exact_root(term)
        if root is None:
            irrational.append(term)
        else:
            rational += root
    whole = sum(1 + isqrt(term.numerator // term.denominator) for term in terms)
    bits = max(32, whole.bit_length() + len(terms).bit_length())
    _, upper = _radical_bounds(irrational, bits)
    return ceil(rational + Fraction(upper, 1 << bits))


def _same_radical_sum(difference: Counter[Fraction]) -> bool:
    # Distinct rational square classes are linearly independent over the rationals.
    classes: dict[Fraction, Fraction] = {}
    for term, count in difference.items():
        if not count:
            continue
        for basis in classes:
            ratio = term / basis
            numerator, denominator = isqrt(ratio.numerator), isqrt(ratio.denominator)
            if numerator**2 == ratio.numerator and denominator**2 == ratio.denominator:
                classes[basis] += count * Fraction(numerator, denominator)
                break
        else:
            classes[term] = Fraction(count)
    return not any(classes.values())


def _less(left: _Radicals, right: _Radicals) -> bool:
    difference = Counter(left)
    difference.subtract(right)
    positive = tuple(term * count**2 for term, count in difference.items() if count > 0)
    negative = tuple(term * count**2 for term, count in difference.items() if count < 0)
    if not positive or not negative:
        return bool(negative)
    if len(positive) == len(negative) == 1:
        return positive[0] < negative[0]

    largest = max(max(positive), max(negative))
    positive = tuple(term / largest for term in positive)
    negative = tuple(term / largest for term in negative)
    bits = 32
    while True:
        low_left, high_left = _radical_bounds(positive, bits)
        low_right, high_right = _radical_bounds(negative, bits)
        if high_left < low_right:
            return True
        if low_left > high_right:
            return False
        if bits == 32 and _same_radical_sum(difference):
            return False
        if bits >= _PENALTY_COMPARISON_BITS:
            raise _WindowSearchLimit
        bits *= 2


def _segment_weight(size: int, total: Fraction, floor: int, penalty: Fraction) -> Fraction:
    weighted = penalty * total
    if weighted >= size * floor**2:
        return 4 * size * weighted
    return (size * floor + weighted / floor) ** 2


def _integer_penalty_count(size: int, weighted_cost: Fraction, floor: int) -> int:
    ratio = weighted_cost / size
    count = (isqrt(1 + 4 * (ratio.numerator // ratio.denominator)) - 1) // 2
    return max(floor, count + (count * (count + 1) < ratio))


def _integer_segment_weight(size: int, total: Fraction, floor: int, penalty: Fraction) -> Fraction:
    weighted = penalty * total
    count = _integer_penalty_count(size, weighted, floor)
    return (size * count + weighted / count) ** 2


def _penalty_layer(
    previous: list[_Radicals | None],
    first_end: int,
    last_end: int,
    floors: Sequence[int],
    prefix: Sequence[Fraction],
    penalty: Fraction,
    segment_weight: _SegmentWeight,
) -> tuple[list[_Radicals | None], list[int]]:
    width = last_end - first_end + 1
    values: list[_Radicals | None] = [None] * width
    parents = [-1] * width

    def fill(low: int, high: int, first: int, last: int) -> None:
        if low > high:
            return
        end = (low + high) // 2
        best: _Radicals | None = None
        split = -1
        for cut in range(first, min(last, end - 1) + 1):
            base = previous[cut - (first_end - 1)]
            assert base is not None
            weight = segment_weight(end - cut, prefix[end] - prefix[cut], floors[end - 1], penalty)
            candidate = (*base, weight)
            if best is None or _less(candidate, best):
                best, split = candidate, cut
        assert best is not None
        values[end - first_end], parents[end - first_end] = best, split
        fill(low, end - 1, first, split)
        fill(end + 1, high, split, last)

    fill(first_end, last_end, first_end - 1, last_end - 1)
    return values, parents


def _minimum_penalized_floor_partition(
    costs: Sequence[Fraction],
    floors: Sequence[int],
    limit: int,
    penalty: Fraction,
    segment_weight: _SegmentWeight = _segment_weight,
) -> tuple[_Radicals, tuple[_Interval, ...]]:
    size = len(floors)
    width = size - limit + 1
    if limit**2 * width * width.bit_length() > _PENALTY_SEGMENT_LIMIT:
        raise _WindowSearchLimit
    prefix = list(accumulate(costs, initial=Fraction(0)))
    values: list[_Radicals | None] = [None] * width
    for end in range(1, width + 1):
        values[end - 1] = (segment_weight(end, prefix[end], floors[end - 1], penalty),)
    parents = [[0] * width]
    for group in range(2, limit + 1):
        values, row = _penalty_layer(values, group, width + group - 1, floors, prefix, penalty, segment_weight)
        parents.append(row)

    best = values[-1]
    assert best is not None
    intervals = []
    end = size
    for group in range(limit, 0, -1):
        left = parents[group - 1][end - group]
        intervals.append((left, end))
        end = left
    return best, tuple(reversed(intervals))


def _penalized_budget_lower_bound(
    costs: Sequence[Fraction], floors: Sequence[int], limit: int, target: Fraction, penalty: Fraction
) -> tuple[int, tuple[_Interval, ...]]:
    """Use the Monge DP for a certificate and its minimizing partition."""
    best, intervals = _minimum_penalized_floor_partition(costs, floors, limit, penalty)
    whole = sum(1 + isqrt(term.numerator // term.denominator) for term in best)
    bits = max(32, whole.bit_length() + len(best).bit_length())
    lower, _ = _radical_bounds(best, bits)
    return ceil(Fraction(lower, 1 << bits) - penalty * target), intervals


def _exact_root(term: Fraction) -> Fraction | None:
    numerator, denominator = isqrt(term.numerator), isqrt(term.denominator)
    if numerator**2 == term.numerator and denominator**2 == term.denominator:
        return Fraction(numerator, denominator)
    return None


def _minimum_penalty_certified_counts(
    coefficients: Sequence[Fraction], minima: Sequence[int], budget: int, limit: int
) -> list[int] | None:
    """Recognize a fixed-budget optimum by minimizing an integer penalty."""
    ordered = sorted(zip(minima, coefficients, range(len(minima)), strict=True))
    floors, costs, indices = zip(*ordered, strict=True)
    if not costs[0] or any(a > b for a, b in pairwise(costs)):
        return None
    try:
        guess = Fraction(budget**2, len(floors) * sum(costs, Fraction(0)))
        _, intervals = _minimum_penalized_floor_partition(costs, floors, limit, guess)
        terms = [(right - left) * sum(costs[left:right], Fraction(0)) for left, right in intervals]
        largest = max(terms)
        bits = max(32, budget.bit_length() + 8)
        lower, upper = _radical_bounds([term / largest for term in terms], bits)
        relaxed_scale = Fraction(lower + upper, 1 << (bits + 1))
        penalty = Fraction(budget**2) / (relaxed_scale**2 * largest)
        # The uncrossing argument for Monge costs uses min and max of
        # feasible counts, which also preserves integrality.
        _, checked = _minimum_penalized_floor_partition(costs, floors, limit, penalty, _integer_segment_weight)
        counts = [0] * len(floors)
        for left, right in checked:
            weighted = penalty * sum(costs[left:right], Fraction(0))
            count = _integer_penalty_count(right - left, weighted, floors[right - 1])
            for index in indices[left:right]:
                counts[index] = count
        return counts if sum(counts) == budget else None
    except _WindowSearchLimit:
        return None
