"""Exact point-cell risk budgets with interval-constrained evaluation weights."""

from collections.abc import Sequence
from fractions import Fraction
from heapq import heapify, heapreplace
from math import ceil

_BOX_WEIGHT_WORK_LIMIT = 1_000_000
_WORK_ERROR = "The box-constrained robust target search exceeds its work limit."


def _minimum_threshold_counts(
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    offset: Fraction,
    threshold: Fraction,
    target: Fraction,
    allowance: int,
    work: int,
) -> tuple[list[int] | None, int]:
    def cost(i: int, count: int) -> Fraction:
        score = Fraction(1, count)
        return lower[i] * score + capacities[i] * max(Fraction(0), score - threshold)

    work -= len(lower)
    if work < 0:
        raise ValueError(_WORK_ERROR)
    counts = [1] * len(lower)
    costs = [cost(i, 1) for i in range(len(lower))]
    risk = offset + sum(costs)
    gains = [(cost(i, 2) - value, i) for i, value in enumerate(costs)]
    heapify(gains)
    extra = 0
    while risk > target:
        gain, i = gains[0]
        if extra == allowance:
            return None, work
        if work == 0:
            raise ValueError(_WORK_ERROR)
        risk += gain
        counts[i] += 1
        extra += 1
        work -= 1
        heapreplace(gains, (cost(i, counts[i] + 1) - cost(i, counts[i]), i))
    return counts, work


def _minimum_balanced_box_counts(
    lower: Sequence[Fraction], upper: Sequence[Fraction], total: int
) -> tuple[list[int], Fraction]:
    size = len(lower)
    base, raised = divmod(total, size)
    if not raised:
        return [base] * size, Fraction(1, base)
    small_caps = set(sorted(range(size), key=upper.__getitem__)[: size - raised])
    large_floors = set(sorted(range(size), key=lower.__getitem__, reverse=True)[:raised])
    cap_mass = sum((upper[i] for i in small_caps), Fraction(0))
    residual_mass = 1 - sum((lower[i] for i in large_floors), Fraction(0))
    if cap_mass <= residual_mass:
        counts = [base if i in small_caps else base + 1 for i in range(size)]
        mass = cap_mass
    else:
        counts = [base + 1 if i in large_floors else base for i in range(size)]
        mass = residual_mass
    return counts, Fraction(1, base + 1) + mass / (base * (base + 1))


def _minimum_box_point_counts(
    lower: list[Fraction], upper: list[Fraction], target: Fraction, allowance: int
) -> list[int] | None:
    """Minimize counts for point cells, where the score of a cell is 1/count."""
    remaining = 1 - sum(lower, Fraction(0))
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    work = _BOX_WEIGHT_WORK_LIMIT
    best = None
    size = len(lower)
    uniform_count = ceil(1 / target)
    allowance = min(allowance, size * (uniform_count - 1))
    lower_total = max(size + 1, sum(max(1, ceil(hi / target)) for hi in upper))
    uniform = Fraction(1, size)
    if all(lo <= uniform <= hi for lo, hi in zip(lower, upper, strict=True)):
        lower_total = max(lower_total, ceil(size / target))
    if lower_total > size + allowance:
        return None
    balanced, risk = _minimum_balanced_box_counts(lower, upper, lower_total)
    if risk <= target:
        return balanced
    # Try low counts first so a shallow optimum shrinks a generous allowance.
    # The threshold must be at most target / remaining.
    count = max(1, ceil(remaining / target))
    if remaining == target * count and any(lower):
        count += 1
    while count <= allowance + 1:
        threshold = Fraction(1, count)
        counts, work = _minimum_threshold_counts(lower, capacities, remaining * threshold, threshold, target, allowance, work)
        if counts is not None:
            total = sum(counts)
            if total == lower_total:
                return counts
            best = counts
            allowance = total - size - 1
        count += 1
    return best


def _minimum_symmetric_point_counts(size: int, lower: Fraction, upper: Fraction, target: Fraction) -> list[int]:
    base = int(1 / target)
    permitted_mass = base * ((base + 1) * target - 1)
    if permitted_mass >= 1:
        return [base] * size
    raised = ceil(size - permitted_mass / upper)
    if lower:
        raised = min(raised, ceil((1 - permitted_mass) / lower))
    return [base + 1] * raised + [base] * (size - raised)
