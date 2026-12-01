"""Exact point-cell risk budgets with interval-constrained evaluation weights."""

from collections.abc import Callable, Sequence
from fractions import Fraction
from heapq import heapify, heapreplace
from itertools import chain
from math import ceil

from torch_bsf._robust_box_continuous import _continuous_box_weights

_BOX_WEIGHT_WORK_LIMIT = 1_000_000
_WORK_ERROR = "The box-constrained robust target search exceeds its work limit."


def _minimum_threshold_counts(
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    floors: Sequence[int],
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
    counts = list(floors)
    costs = [cost(i, floor) for i, floor in enumerate(floors)]
    risk = offset + sum(costs)
    gains = [(cost(i, floor + 1) - value, i) for i, (floor, value) in enumerate(zip(floors, costs, strict=True))]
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


_FixedPointSolver = Callable[[list[Fraction], list[int], Fraction, int], list[int] | None]


def _maximum_box_point_risk(counts: Sequence[int], lower: Sequence[Fraction], upper: Sequence[Fraction]) -> Fraction:
    mass = 1 - sum(lower, Fraction(0))
    risk = sum((lo / count for lo, count in zip(lower, counts, strict=True)), Fraction(0))
    for i in sorted(range(len(counts)), key=counts.__getitem__):
        if not mass:
            break
        added = min(mass, upper[i] - lower[i])
        risk += added / counts[i]
        mass -= added
    return risk


def _complement_box_count_bound(
    lower: Sequence[Fraction], upper: Sequence[Fraction], floors: Sequence[int], target: Fraction
) -> int:
    excluded = max(range(len(floors)), key=floors.__getitem__)
    rest = [i for i in range(len(floors)) if i != excluded]
    size = len(rest)
    level = min((1 - lower[excluded]) / size, min(upper[i] for i in rest))
    if level < max(lower[i] for i in rest) or 1 - size * level > upper[excluded]:
        return 0
    # The uniform mass on the complement bounds its required row total.
    return floors[excluded] + ceil(size**2 * level / target)


def _point_box_certificate(
    lower: list[Fraction], upper: list[Fraction], target: Fraction, allowance: int, fixed_solver: _FixedPointSolver
) -> tuple[int, list[int] | None]:
    size = len(lower)
    maximum_total = size + allowance
    floors = [max(1, ceil(hi / target)) for hi in upper]
    minimum = max(size + 1, sum(floors), _complement_box_count_bound(lower, upper, floors, target))
    uniform = Fraction(1, size)
    admit_uniform = all(lo <= uniform <= hi for lo, hi in zip(lower, upper, strict=True))
    if admit_uniform:
        base = int(1 / target)
        mass = base * ((base + 1) * target - 1)
        minimum = max(minimum, size * base + ceil(size * (1 - mass)))
    if minimum > maximum_total:
        return minimum, None
    balanced, risk = _minimum_balanced_box_counts(lower, upper, minimum)
    if risk <= target:
        return minimum, balanced
    if admit_uniform:
        base, raised = divmod(minimum, size)
        uniform_risk = Fraction(size - raised, size * base) + Fraction(raised, size * (base + 1))
        if uniform_risk == target:
            # Uniform equality requires a balanced design. All such designs
            # at the current total have already been ruled out.
            minimum += 1
            balanced, risk = _minimum_balanced_box_counts(lower, upper, minimum)
            if minimum <= maximum_total and risk <= target:
                return minimum, balanced
        return minimum, None

    # Any admissible fixed distribution supplies an integer lower bound.
    # Clipped equal weights maximize its continuous lower bound.
    weights = _continuous_box_weights(lower, upper)
    candidate = fixed_solver(weights, [1] * size, target, allowance)
    if candidate is None:
        return maximum_total + 1, None
    minimum = max(minimum, sum(candidate))
    if _maximum_box_point_risk(candidate, lower, upper) <= target:
        return minimum, candidate
    return minimum, None


def _point_threshold_ranges(
    floors: Sequence[int], capacities: Sequence[Fraction], remaining: Fraction, extra: int
) -> list[tuple[int, int]]:
    active = [(floor, capacity) for floor, capacity in zip(floors, capacities, strict=True) if capacity]
    slack_mass = sum((capacity for _, capacity in active), Fraction(0)) - remaining
    high_count = 0
    for capacity in sorted((cap for _, cap in active), reverse=True):
        high_count += 1
        slack_mass -= capacity
        if slack_mass < 0:
            break
    # At most high_count - 1 cells can exceed this count, so there is
    # always enough probability capacity among the cells at or below it.
    maximum_count = max(floor for floor, _ in active) + extra // high_count
    ranges: list[tuple[int, int]] = []
    for start in sorted({floor for floor, _ in active}):
        end = min(start + extra, maximum_count)
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    return ranges


def _point_threshold_trials(
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    floors: list[int],
    target: Fraction,
    extra: int,
    lower_total: int,
    work: int,
) -> tuple[list[int] | None, int]:
    remaining = 1 - sum(lower, Fraction(0))
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    floor_total = sum(floors)
    intervals = _point_threshold_ranges(floors, capacities, remaining, extra)
    work -= len(floors) + sum(end - start + 1 for start, end in intervals)
    if work < 0:
        raise ValueError(_WORK_ERROR)
    trials = chain.from_iterable(range(start, end + 1) for start, end in intervals)
    best = None
    highest_floor = max(floors)
    mandatory_risk = sum(lo / (floor + extra) for lo, floor in zip(lower, floors, strict=True))
    for count in trials:
        if count > highest_floor + extra:
            break
        threshold = Fraction(1, count)
        offset = remaining * threshold
        if offset + mandatory_risk > target:
            continue
        candidate, work = _minimum_threshold_counts(lower, capacities, floors, offset, threshold, target, extra, work)
        if candidate is not None:
            total = sum(candidate)
            if total == lower_total:
                return candidate, work
            best = candidate
            extra = total - floor_total - 1
            mandatory_risk = sum(lo / (floor + extra) for lo, floor in zip(lower, floors, strict=True))
    return best, work


def _minimum_box_point_counts(
    lower: list[Fraction], upper: list[Fraction], target: Fraction, allowance: int, fixed_solver: _FixedPointSolver
) -> list[int] | None:
    """Minimize counts for point cells, where the score of a cell is 1/count."""
    size = len(lower)
    uniform_count = ceil(1 / target)
    allowance = min(allowance, size * (uniform_count - 1))
    lower_total, witness = _point_box_certificate(lower, upper, target, allowance, fixed_solver)
    if witness is not None:
        return witness
    maximum_total = size + allowance
    if lower_total > maximum_total:
        return None

    floors = [max(1, ceil(hi / target)) for hi in upper]
    floor_total = sum(floors)
    if _maximum_box_point_risk(floors, lower, upper) <= target:
        return floors
    extra = maximum_total - floor_total
    if not extra:
        return None
    lower_total = max(lower_total, floor_total + 1)
    work = _BOX_WEIGHT_WORK_LIMIT
    limit = min(extra, max(1, lower_total - floor_total))
    while True:
        counts, work = _point_threshold_trials(lower, upper, floors, target, limit, lower_total, work)
        if counts is not None or limit == extra:
            return counts
        limit = min(2 * limit, extra)


def _minimum_symmetric_point_counts(size: int, lower: Fraction, upper: Fraction, target: Fraction) -> list[int]:
    base = int(1 / target)
    permitted_mass = base * ((base + 1) * target - 1)
    if permitted_mass >= 1:
        return [base] * size
    raised = ceil(size - permitted_mass / upper)
    if lower:
        raised = min(raised, ceil((1 - permitted_mass) / lower))
    return [base + 1] * raised + [base] * (size - raised)
