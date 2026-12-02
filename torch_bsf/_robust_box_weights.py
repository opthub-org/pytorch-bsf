"""Exact point-cell risk budgets with interval-constrained evaluation weights."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from functools import cache, lru_cache, partial
from heapq import heapify, heapreplace, nsmallest
from itertools import accumulate, chain, pairwise
from math import ceil, isqrt, lcm
from typing import Protocol

from torch_bsf._capped_risk_budget import _first_sufficient_index
from torch_bsf._chart_floor_relaxation import floor_chart_weight_trials
from torch_bsf._endpoint_marginals import _endpoint_slice_charger
from torch_bsf._robust_box_continuous import _continuous_box_weights

_BOX_WEIGHT_WORK_LIMIT = 1_000_000
_CHART_TRIAL_THRESHOLD_WORK_LIMIT = 4_096
_CHART_TRIAL_ALLOCATION_WORK_LIMIT = 4_096
_WORK_ERROR = "The box-constrained robust target search exceeds its work limit."


class _ChartThresholdWorkExhausted(ValueError):
    """The exact chart threshold search has exhausted its work allowance."""


def _point_score(_: int, count: int) -> Fraction:
    return Fraction(1, count)


def _minimum_threshold_counts(
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    floors: Sequence[int],
    offset: Fraction,
    threshold: Fraction,
    target: Fraction,
    allowance: int,
    work: int,
    *,
    score: Callable[[int, int], Fraction] = _point_score,
) -> tuple[list[int] | None, int]:
    def cost(i: int, count: int) -> Fraction:
        value = score(i, count)
        return lower[i] * value + capacities[i] * max(Fraction(0), value - threshold)

    work -= len(lower)
    if work < 0:
        raise _ChartThresholdWorkExhausted(_WORK_ERROR)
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
            raise _ChartThresholdWorkExhausted(_WORK_ERROR)
        risk += gain
        counts[i] += 1
        extra += 1
        work -= 1
        if extra < allowance:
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


def _capacity_extra_cutoff(capacities: Sequence[Fraction], remaining: Fraction, extra: int) -> int:
    slack_mass = sum(capacities, Fraction(0)) - remaining
    high_count = 0
    for capacity in sorted(capacities, reverse=True):
        high_count += 1
        slack_mass -= capacity
        if slack_mass < 0:
            break
    return extra // high_count


def _point_threshold_ranges(
    floors: Sequence[int], capacities: Sequence[Fraction], remaining: Fraction, extra: int
) -> list[tuple[int, int]]:
    active = [(floor, capacity) for floor, capacity in zip(floors, capacities, strict=True) if capacity]
    # At most h - 1 cells receive more than the cutoff, where the
    # h largest capacities are the first to exceed the slack mass.
    cutoff = _capacity_extra_cutoff([capacity for _, capacity in active], remaining, extra)
    maximum_count = max(floor for floor, _ in active) + cutoff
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
        raise _ChartThresholdWorkExhausted(_WORK_ERROR)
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


_ChartProfile = Sequence[tuple[int, Fraction]]
_SharedChartBlocks = tuple[_ChartProfile, Sequence[_ChartProfile]]


def _symmetric_shared_chart_support(profiles: Sequence[_ChartProfile], floors: Sequence[int]) -> _SharedChartBlocks | None:
    if len(profiles) < 3 or any(len(profile) < 2 for profile in profiles):
        return None
    charts = [dict(profile) for profile in profiles]
    shared = set(charts[0]).intersection(*charts[1:])
    if not shared:
        return None
    common = tuple((i, cost) for i, cost in profiles[0] if i in shared)
    if any(chart[i] != cost for chart in charts[1:] for i, cost in common):
        return None
    private = [
        sorted(
            ((i, cost) for i, cost in profile if i not in shared),
            key=lambda entry: (entry[1], floors[entry[0]]),
        )
        for profile in profiles
    ]
    template = [(cost, floors[i]) for i, cost in private[0]]
    seen: set[int] = set()
    for group in private:
        indices = {i for i, _ in group}
        if not template or not seen.isdisjoint(indices) or [(cost, floors[i]) for i, cost in group] != template:
            return None
        seen.update(indices)
    return common, private


class _ChargedChartCountSolver(Protocol):
    def __call__(
        self, total: int, floors: list[int], coefficients: Sequence[Fraction], /, *, charge: Callable[[int], None]
    ) -> list[int]: ...


class _ChargedChartBudgetSolver(Protocol):
    def __call__(
        self,
        coefficients: list[Fraction],
        floors: list[int],
        target: Fraction,
        /,
        *,
        charge: Callable[[int], None],
        total_cap: int,
    ) -> int: ...


def _symmetric_uniform_minimum(
    support: _SharedChartBlocks,
    floors: Sequence[int],
    lower: Fraction,
    upper: Fraction,
    target: Fraction,
    allowance: int,
    count_solver: _ChargedChartCountSolver,
    budget_solver: _ChargedChartBudgetSolver,
    charge: Callable[[int], None],
) -> tuple[int, list[int] | None] | None:
    common, private = support
    size = len(private)
    uniform = [*common, *((i, cost / size) for group in private for i, cost in group)]
    local_floors = [floors[i] for i, _ in uniform]
    costs = [cost for _, cost in uniform]
    cap = sum(local_floors) + allowance
    optimistic = sum(cost / (floor + allowance) for cost, floor in zip(costs, local_floors, strict=True))
    if optimistic > target:
        return None
    budget = budget_solver(costs, local_floors, target, charge=charge, total_cap=cap)
    if budget > cap:
        return None
    plan = count_solver(budget, local_floors, costs, charge=charge)
    counts = _realize_chart_block_rows((uniform,), (plan,), floors)
    common_risk = sum((cost / counts[i] for i, cost in common), Fraction(0))
    scores = [common_risk + sum((cost / counts[i] for i, cost in group), Fraction(0)) for group in private]
    risk = _box_upper_risk(scores, [lower] * size, [upper - lower] * size, 1 - size * lower)
    return budget, counts if risk <= target else None


class _ChartBlockRisk(Protocol):
    def __call__(self, subtotal: int, /, *, shared: bool) -> Fraction: ...


def _optimal_symmetric_chart_split(
    total: int,
    size: int,
    lower: Fraction,
    upper: Fraction,
    shared_minimum: int,
    private_minimum: int,
    floors_total: int,
    block_risk: _ChartBlockRisk,
    charge: Callable[[int], None],
) -> tuple[Fraction, int]:
    def for_residue(residue: int) -> tuple[Fraction, int]:
        first = shared_minimum + residue
        smaller, raised = divmod(total - first, size)
        mass = min((size - raised) * upper, 1 - raised * lower)

        def risk(step: int, first: int = first, smaller: int = smaller, mass: Fraction = mass) -> Fraction:
            charge(1)
            count = smaller - step
            return (
                block_risk(first + step * size, shared=True)
                + mass * block_risk(count, shared=False)
                + (1 - mass) * block_risk(count + 1, shared=False)
            )

        # With the residue fixed, the mixture weights stay fixed
        # and each optimal block score is discretely convex.
        last = smaller - private_minimum
        step = _first_sufficient_index(0, last, lambda k: risk(k) <= risk(k + 1))
        return risk(step), first + step * size

    return min(for_residue(residue) for residue in range(min(size, total - floors_total + 1)))


def _minimum_symmetric_shared_chart_counts(
    support: _SharedChartBlocks,
    floors: Sequence[int],
    lower: Fraction,
    upper: Fraction,
    target: Fraction,
    allowance: int,
    count_solver: _ChargedChartCountSolver,
    budget_solver: _ChargedChartBudgetSolver,
) -> list[int] | None:
    common, private = support
    floor_risk = sum((cost / floors[i] for i, cost in (*common, *private[0])), Fraction(0))
    if floor_risk <= target:
        return list(floors)
    size = len(private)
    common_costs, private_costs = ([cost for _, cost in group] for group in (common, private[0]))
    common_floors, private_floors = ([floors[i] for i, _ in group] for group in (common, private[0]))
    shared_minimum, private_minimum = sum(common_floors), sum(private_floors)
    floors_total = shared_minimum + size * private_minimum
    charge = _endpoint_slice_charger(_BOX_WEIGHT_WORK_LIMIT)
    singleton = len(common_costs) == len(private_costs) == 1
    if singleton:
        minimum = floors_total
        balanced = ceil((common_costs[0] + private_costs[0]) / target)
        maximum = min(minimum + allowance, max(shared_minimum, balanced) + size * max(private_minimum, balanced))
    else:
        uniform = _symmetric_uniform_minimum(
            support, floors, lower, upper, target, allowance, count_solver, budget_solver, charge
        )
        if uniform is None:
            return None
        minimum, witness = uniform
        if witness is not None:
            return witness
        # Equalize the private subtotals to make the score weight-invariant.
        maximum = min(floors_total + allowance, minimum + size - 1)

    @lru_cache(maxsize=256)
    def block_risk(subtotal: int, *, shared: bool) -> Fraction:
        costs, minima = (common_costs, common_floors) if shared else (private_costs, private_floors)
        if len(costs) == 1:
            return costs[0] / subtotal
        counts = count_solver(subtotal, minima, costs, charge=charge)
        return sum((cost / count for cost, count in zip(costs, counts, strict=True)), Fraction(0))

    optimum = partial(
        _optimal_symmetric_chart_split,
        size=size,
        lower=lower,
        upper=upper,
        shared_minimum=shared_minimum,
        private_minimum=private_minimum,
        floors_total=floors_total,
        block_risk=block_risk,
        charge=charge,
    )
    total: int | None
    if singleton:
        if optimum(maximum)[0] > target:
            return None
        total = _first_sufficient_index(minimum, maximum, lambda n: optimum(n)[0] <= target)
    else:
        total = _minimum_feasible_chart_split(optimum, target, minimum, maximum)
    if total is None:
        return None
    _, shared = optimum(total)
    smaller, raised = divmod(total - shared, size)
    allocate = partial(count_solver, charge=charge) if not singleton else lambda n, floors, costs: [n]
    common_plan = allocate(shared, common_floors, common_costs)
    plans = [allocate(smaller + k, private_floors, private_costs) for k in range(1 + bool(raised))]
    private_plans = [plans[i < raised] for i in range(size)]
    return _realize_chart_block_rows((common, *private), (common_plan, *private_plans), floors)


def _realize_chart_block_rows(groups: Sequence[_ChartProfile], plans: Sequence[list[int]], floors: Sequence[int]) -> list[int]:
    counts = list(floors)
    for group, plan in zip(groups, plans, strict=True):
        for (face, _), count in zip(group, plan, strict=True):
            counts[face] = count
    return counts


def _minimum_symmetric_point_counts(size: int, lower: Fraction, upper: Fraction, target: Fraction) -> list[int]:
    base = int(1 / target)
    permitted_mass = base * ((base + 1) * target - 1)
    if permitted_mass >= 1:
        return [base] * size
    raised = ceil(size - permitted_mass / upper)
    if lower:
        raised = min(raised, ceil((1 - permitted_mass) / lower))
    return [base + 1] * raised + [base] * (size - raised)


def _chart_risk_stream(costs: Sequence[Fraction], floors: Sequence[int], allowance: int) -> Iterator[Fraction]:
    counts = list(floors)
    risk = sum((cost / floor for cost, floor in zip(costs, floors, strict=True)), Fraction(0))
    yield risk
    gains = [(-cost / (floor * (floor + 1)), i) for i, (cost, floor) in enumerate(zip(costs, floors, strict=True))]
    heapify(gains)
    for _ in range(allowance):
        decrease, i = gains[0]
        risk += decrease
        yield risk
        counts[i] += 1
        heapreplace(gains, (-costs[i] / (counts[i] * (counts[i] + 1)), i))


def _chart_risk_prefix(costs: Sequence[Fraction], floors: Sequence[int], allowance: int) -> list[Fraction]:
    return list(_chart_risk_stream(costs, floors, allowance))


def _box_upper_risk(
    scores: Sequence[Fraction], lower: Sequence[Fraction], capacities: Sequence[Fraction], remaining: Fraction
) -> Fraction:
    risk = sum((weight * score for weight, score in zip(lower, scores, strict=True)), Fraction(0))
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        if not remaining:
            break
        weight = min(remaining, capacities[i])
        risk += weight * scores[i]
        remaining -= weight
    return risk


def _finish_chart_gain_ties(higher: list[int], tied: Sequence[int], needed: int, allowance: int) -> list[int] | None:
    if sum(higher) + needed > allowance:
        return None
    for chart, hi in enumerate(tied):
        added = min(needed, hi - higher[chart])
        higher[chart] += added
        needed -= added
    return higher


def _minimum_threshold_chart_counts(
    scores: Sequence[Sequence[Fraction]],
    decreases: Sequence[Sequence[Fraction]],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    threshold: Fraction,
    target: Fraction,
    allowance: int,
    work: int,
) -> tuple[list[int] | None, int]:
    def risk(counts: Sequence[int]) -> Fraction:
        return sum(
            (
                lo * row[k] + cap * max(Fraction(0), row[k] - threshold)
                for row, lo, cap, k in zip(scores, lower, capacities, counts, strict=True)
            ),
            Fraction(0),
        )

    def negative_gain(i: int, k: int) -> Fraction:
        drop = decreases[i][k]
        first = scores[i][k]
        return -(lower[i] * drop + capacities[i] * min(drop, max(Fraction(0), first - threshold)))

    size = len(scores)
    zero = [0] * size
    if risk(zero) <= target:
        return zero, work
    # Each chart supplies a descending sequence of marginal improvements.
    # Compare entire prefixes with the target at each pivot, keeping both
    # sides of a tie so the final increments can be counted in one step.
    left, right = zero.copy(), [min(allowance, len(row) - 1) for row in scores]
    best = None
    keys = [partial(negative_gain, i) for i in range(size)]
    while True:
        i = max(range(size), key=lambda j: right[j] - left[j])
        if left[i] == right[i]:
            return best, work
        work -= size
        if work < 0:
            raise _ChartThresholdWorkExhausted(_WORK_ERROR)
        pivot = negative_gain(i, (left[i] + right[i]) // 2)
        intervals = [range(lo, hi) for lo, hi in zip(left, right, strict=True)]
        higher = [lo + bisect_left(indices, pivot, key=key) for lo, indices, key in zip(left, intervals, keys, strict=True)]
        higher_risk = risk(higher)
        if higher_risk <= target:
            best = _finish_chart_gain_ties(higher.copy(), higher, 0, allowance) or best
            right = higher
            continue
        tied = [lo + bisect_right(indices, pivot, key=key) for lo, indices, key in zip(left, intervals, keys, strict=True)]
        if risk(tied) > target:
            if sum(tied) >= allowance:
                return best, work
            left = tied
            continue
        needed = ceil((higher_risk - target) / -pivot)
        return _finish_chart_gain_ties(higher, tied, needed, allowance) or best, work


def _optimistic_chart_threshold_range(
    smallest: Sequence[Fraction],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    target: Fraction,
) -> tuple[Fraction, Fraction] | None:
    """Bound useful thresholds from the largest optimistic minimizer onward."""
    risk = sum(
        (a * score for a, score in zip(lower, smallest, strict=True) if a),
        Fraction(0),
    )
    breakpoints = sorted((score, cap) for score, cap in zip(smallest, capacities, strict=True) if cap)
    unfilled = remaining
    for index in range(len(breakpoints) - 1, -1, -1):
        value, capacity = breakpoints[index]
        added = min(unfilled, capacity)
        risk += added * value
        unfilled -= added
        if not unfilled:
            break
    else:
        raise AssertionError("Residual capacities must cover their remaining mass.")
    if risk > target:
        return None

    first = current = value
    higher = index + 1
    while higher < len(breakpoints) and breakpoints[higher][0] == current:
        higher += 1
    rate = remaining - sum((cap for _, cap in breakpoints[higher:]), Fraction(0))
    for value, capacity in breakpoints[higher:]:
        following = risk + rate * (value - current)
        if following > target:
            return first, current + (target - risk) / rate
        current, risk = value, following
        rate += capacity
    return first, current + (target - risk) / remaining


def _minimum_chart_allowance(
    scores: Sequence[Sequence[Fraction]],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    target: Fraction,
    allowance: int,
    work: int,
    *,
    minimum_total: int = 0,
) -> tuple[list[int] | None, int]:
    cutoff = _capacity_extra_cutoff(capacities, remaining, allowance)
    threshold_floor = min(row[min(cutoff, len(row) - 1)] for row, capacity in zip(scores, capacities, strict=True) if capacity)
    windows = _optimistic_chart_threshold_range([row[-1] for row in scores], lower, capacities, remaining, target)
    if windows is None:
        return None, work
    first_threshold, last_threshold = windows
    threshold_floor = max(threshold_floor, first_threshold)
    thresholds = {
        value
        for row, capacity in zip(scores, capacities, strict=True)
        if capacity
        for value in row
        if threshold_floor <= value <= last_threshold
    }

    decreases = [tuple(a - b for a, b in pairwise(row)) for row in scores]
    best = None
    for threshold in sorted(thresholds, reverse=True):
        counts, work = _minimum_threshold_chart_counts(
            scores, decreases, lower, capacities, threshold, target - remaining * threshold, allowance, work
        )
        if counts is not None:
            best = counts
            allowance = sum(counts) - 1
            if allowance < minimum_total:
                break
    return best, work


def _minimum_independent_chart_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    maximum_weights: Sequence[Fraction],
    target: Fraction,
    allowance: int,
    fixed_solver: _FixedPointSolver,
) -> list[int] | None:
    increments = []
    for (costs, floors), weight in zip(groups, maximum_weights, strict=True):
        counts = fixed_solver(costs, floors, target / weight, allowance)
        if counts is None:
            return None
        extra = sum(counts) - sum(floors)
        increments.append(extra)
        allowance -= extra
    return increments


_ChartCountSolver = Callable[[int, list[int], Sequence[Fraction]], list[int]]


def _minimum_symmetric_chart_increments(
    group: tuple[list[Fraction], list[int]],
    size: int,
    lower: Fraction,
    upper: Fraction,
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
) -> list[int] | None:
    costs, floors = group
    floor_total = sum(floors)

    def score(extra: int) -> Fraction:
        counts = count_solver(floor_total + extra, floors, costs)
        return sum((cost / count for cost, count in zip(costs, counts, strict=True)), Fraction(0))

    def meets(extra: int) -> bool:
        base, raised = divmod(extra, size)
        high = score(base)
        if not raised:
            return high <= target
        low = score(base + 1)
        mass = min((size - raised) * upper, 1 - raised * lower)
        return low + mass * (high - low) <= target

    if not meets(allowance):
        return None
    first, last = 0, allowance
    while first < last:
        middle = (first + last) // 2
        if meets(middle):
            last = middle
        else:
            first = middle + 1
    base, raised = divmod(first, size)
    return [base + 1] * raised + [base] * (size - raised)


def _minimum_chart_threshold_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    target: Fraction,
    allowance: int,
    *,
    widths: Sequence[int] | None = None,
    minimum_total: int = 0,
    work_limit: int | None = None,
) -> list[int] | None:
    maximum = allowance if widths is None else min(allowance, sum(widths))
    if maximum < minimum_total:
        return None
    work = _BOX_WEIGHT_WORK_LIMIT if work_limit is None else work_limit
    base_work = sum(len(group) for group, _ in groups)
    limit = min(max(1, minimum_total), maximum)
    while True:
        lengths = [limit] * len(groups) if widths is None else [min(width, limit) for width in widths]
        work -= base_work + sum(lengths)
        if work < 0:
            raise _ChartThresholdWorkExhausted(_WORK_ERROR)
        scores = [_chart_risk_prefix(costs, floors, length) for (costs, floors), length in zip(groups, lengths, strict=True)]
        counts, work = _minimum_chart_allowance(
            scores, lower, capacities, remaining, target, limit, work, minimum_total=minimum_total
        )
        if counts is not None or limit == maximum:
            return counts
        limit = min(1 << limit.bit_length(), maximum)


def _minimum_two_chart_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    *,
    minimum_total: int,
) -> list[int] | None:
    minimum_weight = max(lower[0], 1 - upper[1])
    maximum_weight = min(upper[0], 1 - lower[1])
    floor_totals = [sum(floors) for _, floors in groups]

    def score(chart: int, extra: int) -> Fraction:
        costs, floors = groups[chart]
        counts = count_solver(floor_totals[chart] + extra, floors, costs)
        return sum((cost / count for cost, count in zip(costs, counts, strict=True)), Fraction(0))

    @cache
    def best_split(total: int) -> tuple[Fraction, int]:
        def risk(first: int) -> Fraction:
            a, b = score(0, first), score(1, total - first)
            weight = maximum_weight if a >= b else minimum_weight
            return weight * a + (1 - weight) * b

        # The maximum of the two endpoint risks is discretely convex.
        return _minimum_convex_chart_split(risk, total, 0, 1)

    total = _minimum_feasible_chart_split(best_split, target, minimum_total, allowance)
    if total is None:
        return None
    _, split = best_split(total)
    return [split, total - split]


def _minimum_convex_chart_split(
    risk: Callable[[int], Fraction], total: int, residue: int, stride: int
) -> tuple[Fraction, int]:
    first, last = 0, (total - residue) // stride
    while first < last:
        middle = (first + last) // 2
        split = residue + middle * stride
        if risk(split + stride) >= risk(split):
            last = middle
        else:
            first = middle + 1
    split = residue + first * stride
    return risk(split), split


def _minimum_feasible_chart_split(
    best_split: Callable[[int], tuple[Fraction, int]], target: Fraction, minimum_total: int, allowance: int
) -> int | None:
    # Search outward from the necessary fixed-weight total. For tightly
    # bracketed targets this avoids solving at every bit of a loose row cap.
    first = last = minimum_total
    step = 1
    while best_split(last)[0] > target:
        if last == allowance:
            return None
        first, last = last + 1, min(allowance, last + step)
        step *= 2
    while first < last:
        middle = (first + last) // 2
        if best_split(middle)[0] <= target:
            last = middle
        else:
            first = middle + 1
    return first


def _interchangeable_charts(
    groups: Sequence[tuple[list[Fraction], list[int]]], lower: Sequence[Fraction], upper: Sequence[Fraction]
) -> bool:
    if lower.count(lower[0]) != len(groups) or upper.count(upper[0]) != len(groups):
        return False
    template = sorted(zip(*groups[0], strict=True))
    return all(sorted(zip(costs, floors, strict=True)) == template for costs, floors in groups[1:])


def _two_chart_classes(
    groups: Sequence[tuple[list[Fraction], list[int]]], lower: list[Fraction], upper: list[Fraction]
) -> tuple[list[int], list[int]] | None:
    classes: dict[tuple[Fraction, Fraction, tuple[tuple[Fraction, int], ...]], list[int]] = {}
    for i, ((costs, floors), lo, hi) in enumerate(zip(groups, lower, upper, strict=True)):
        key = (lo, hi, tuple(sorted(zip(costs, floors, strict=True))))
        classes.setdefault(key, []).append(i)
        if len(classes) > 2:
            return None
    if len(classes) != 2:
        return None
    first, second = classes.values()
    return (first, second) if lcm(len(first), len(second)) <= 64 else None


def _balanced_class_increments(total: int, split: int, classes: tuple[list[int], list[int]]) -> list[int]:
    first, second = classes
    counts = [0] * (len(first) + len(second))
    for indices, extra in ((first, split), (second, total - split)):
        each, raised = divmod(extra, len(indices))
        for position, chart in enumerate(indices):
            counts[chart] = each + (position < raised)
    return counts


def _minimum_two_class_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    *,
    classes: tuple[list[int], list[int]],
    minimum_total: int,
) -> list[int] | None:
    stride = lcm(*(len(indices) for indices in classes))
    capacities = [b - a for a, b in zip(lower, upper, strict=True)]
    remaining = 1 - sum(lower, Fraction(0))

    @cache
    def score(chart: int, extra: int) -> Fraction:
        costs, floors = groups[chart]
        rows = count_solver(sum(floors) + extra, floors, costs)
        return sum((cost / count for cost, count in zip(costs, rows, strict=True)), Fraction(0))

    @cache
    def best_split(total: int) -> tuple[Fraction, int]:
        def risk(split: int) -> Fraction:
            increments = _balanced_class_increments(total, split, classes)
            scores = [Fraction(0)] * len(groups)
            for indices in classes:
                for chart in indices:
                    scores[chart] = score(indices[0], increments[chart])
            return _box_upper_risk(scores, lower, capacities, remaining)

        # The number of raised charts stays fixed in each residue. Each
        # chart risk is discretely convex along the stride, as is the robust maximum.
        return min(_minimum_convex_chart_split(risk, total, residue, stride) for residue in range(min(stride, total + 1)))

    total = _minimum_feasible_chart_split(best_split, target, minimum_total, allowance)
    if total is None:
        return None
    return _balanced_class_increments(total, best_split(total)[1], classes)


def _effective_chart_scale(costs: Sequence[Fraction], precision: int) -> Fraction:
    """Approximate the squared sum of roots relative to the largest cost."""
    reference = max(costs)
    unit = 1 << precision
    roots = []
    for cost in costs:
        normalized = cost / reference
        numerator, denominator = isqrt(normalized.numerator), isqrt(normalized.denominator)
        if numerator**2 == normalized.numerator and denominator**2 == normalized.denominator:
            root = Fraction(numerator, denominator)
        else:
            root = Fraction(isqrt(normalized.numerator * unit**2 // normalized.denominator), unit)
        roots.append(root)
    return reference * sum(roots, Fraction(0)) ** 2


def _fixed_chart_candidate(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    fixed_solver: _FixedPointSolver,
    *,
    weights: list[Fraction] | None = None,
) -> tuple[list[int], list[Fraction], list[Fraction]] | None:
    # Approximation affects only the choice of an admissible certificate.
    # The fixed-weight solve and its worst-case check use exact arithmetic.
    if weights is None:
        precision = max(64, allowance.bit_length() + 16)
        weights = _continuous_box_weights(lower, upper, [_effective_chart_scale(costs, precision) for costs, _ in groups])
    costs = [weight * cost for weight, (group, _) in zip(weights, groups, strict=True) for cost in group]
    floors = [floor for _, group in groups for floor in group]
    plan = fixed_solver(costs, floors, target, allowance)
    if plan is None:
        return None
    positions = accumulate((len(group) for group, _ in groups), initial=0)
    increments, scores = [], []
    for (group, minima), (first, last) in zip(groups, pairwise(positions), strict=True):
        rows = plan[first:last]
        increments.append(sum(rows) - sum(minima))
        scores.append(sum((cost / count for cost, count in zip(group, rows, strict=True)), Fraction(0)))
    return increments, scores, weights


def _first_chart_true(lower: int, upper: int, predicate: Callable[[int], bool]) -> int:
    while lower < upper:
        middle = (lower + upper) // 2
        if predicate(middle):
            upper = middle
        else:
            lower = middle + 1
    return lower


def _chart_marginal_interval(
    costs: list[Fraction],
    floors: list[int],
    weight: Fraction,
    reference: Sequence[int],
    allowance: int,
    price: Fraction,
    slack: Fraction,
    count_solver: _ChartCountSolver,
) -> tuple[int, int]:
    base = sum(floors)
    center = sum(reference) - base
    attained = sum((cost / count for cost, count in zip(costs, reference, strict=True)), Fraction(0))

    def allowed(extra: int) -> bool:
        design = count_solver(base + extra, floors, costs)
        score = sum((cost / count for cost, count in zip(costs, design, strict=True)), Fraction(0))
        return weight * (score - attained) + price * (extra - center) <= slack

    first = _first_chart_true(0, center, allowed)
    last = allowance if allowed(allowance) else _first_chart_true(center, allowance, lambda n: not allowed(n)) - 1
    return first, last


def _chart_tilt_masses(weights: Sequence[Fraction], lower: Sequence[Fraction], upper: Sequence[Fraction]) -> list[Fraction]:
    donors = nsmallest(
        2, ((1 - floor / weight, i) for i, (weight, floor) in enumerate(zip(weights, lower, strict=True)) if weight)
    )
    masses = []
    for chart, (weight, cap) in enumerate(zip(weights, upper, strict=True)):
        if weight == 1:
            masses.append(Fraction(1))
            continue
        other_limit = next((limit for limit, i in donors if i != chart), Fraction(1))
        masses.append(min((cap - weight) / (1 - weight), other_limit))
    return masses


def _chart_marginal_windows(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    weights: Sequence[Fraction],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    minimum_total: int,
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
) -> tuple[list[int], list[int]] | None:
    weighted = [w * cost for w, (costs, _) in zip(weights, groups, strict=True) for cost in costs]
    minima = [n for _, floors in groups for n in floors]
    plan = count_solver(sum(minima) + minimum_total, minima, weighted)
    # One supporting weighted marginal applies to every chart jointly.
    price = max(cost / (n * (n + 1)) for cost, n in zip(weighted, plan, strict=True))
    score = sum((cost / n for cost, n in zip(weighted, plan, strict=True)), Fraction(0))
    slack = target - score + price * (allowance - minimum_total)
    if slack < 0:
        return None

    ends = accumulate((len(floors) for _, floors in groups), initial=0)
    intervals = [
        _chart_marginal_interval(costs, floors, weight, plan[a:b], allowance, price, slack, count_solver)
        for (costs, floors), weight, (a, b) in zip(groups, weights, pairwise(ends), strict=True)
    ]
    first, last = map(list, zip(*intervals, strict=True))
    for i, tilt in enumerate(_chart_tilt_masses(weights, lower, upper)):
        if not tilt:
            continue
        costs, floors = groups[i]
        local = fixed_solver(costs, floors, target + slack * (1 / tilt - 1), last[i])
        if local is None:
            return None
        first[i] = max(first[i], sum(local) - sum(floors))
    return first, last


def _maximizing_chart_weights(
    scores: Sequence[Fraction], lower: Sequence[Fraction], capacities: Sequence[Fraction], remaining: Fraction
) -> list[Fraction]:
    weights = list(lower)
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        if not remaining:
            break
        added = min(remaining, capacities[i])
        weights[i] += added
        remaining -= added
    return weights


def _largest_supporting_marginal(
    selected: Sequence[Fraction | None],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
) -> Fraction:
    right = min(b * value for b, value in zip(upper, selected, strict=True) if value is not None)
    changes = sorted(
        (a * value, 1 / value) for a, value in zip(lower, selected, strict=True) if value is not None and a * value < right
    )
    mass = sum(lower, Fraction(0))
    price = slope = Fraction(0)
    for knot, delta in changes:
        advanced = mass + slope * (knot - price)
        if advanced > 1:
            return price + (1 - mass) / slope
        price, mass, slope = knot, advanced, slope + delta
    if mass + slope * (right - price) > 1:
        return price + (1 - mass) / slope
    return right


def _marginal_chart_profile(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    plans: Sequence[Sequence[int]],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    goal: Fraction,
) -> list[Fraction] | None:
    next_gains = []
    last_gains = []
    for (group, minima), counts in zip(groups, plans, strict=True):
        first = max(cost / (n * (n + 1)) for cost, n in zip(group, counts, strict=True))
        last = min(
            (cost / (n * (n - 1)) for cost, n, p in zip(group, counts, minima, strict=True) if n > p),
            default=None,
        )
        if last is not None and first > last:
            return None
        next_gains.append(first)
        last_gains.append(last)
    if all(gain is None for gain in last_gains):
        return None
    margin = _largest_supporting_marginal(last_gains, lower, upper)
    if not margin:
        return None
    lo = [a if gain is None else max(a, margin / gain) for a, gain in zip(lower, last_gains, strict=True)]
    hi = [min(b, margin / gain) for b, gain in zip(upper, next_gains, strict=True)]
    if any(a > b for a, b in zip(lo, hi, strict=True)) or not sum(lo) <= 1 <= sum(hi):
        return None
    scores = [
        sum((cost / n for cost, n in zip(group, counts, strict=True)), Fraction(0))
        for (group, _), counts in zip(groups, plans, strict=True)
    ]
    weights = _maximizing_chart_weights(
        scores,
        lo,
        [b - a for a, b in zip(lo, hi, strict=True)],
        1 - sum(lo, Fraction(0)),
    )
    if sum(w * q for w, q in zip(weights, scores, strict=True)) + margin > goal:
        return weights
    return None


def _floor_sensitive_chart_weights(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    target: Fraction,
    allowance: int,
    fixed_solver: _FixedPointSolver,
) -> list[Fraction] | None:
    scales = []
    for costs, floors in groups:
        counts = fixed_solver(costs, floors, target, allowance)
        if counts is None:
            return None
        rate = max(cost / count**2 for cost, count in zip(costs, counts, strict=True))
        scales.append(1 / rate)
    return _continuous_box_weights(lower, upper, scales)


def _near_floor_chart_probe(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    target: Fraction,
    minimum_total: int,
    allowance: int,
) -> list[int] | None:
    initial = min(allowance, max(1, minimum_total))
    table_work = sum(len(costs) + initial for costs, _ in groups)
    # A small starting table can afford several exact expansions.
    work = min(_BOX_WEIGHT_WORK_LIMIT, 1 << 16, 8 * (table_work + 16 * len(groups)))
    if table_work > work:
        return None
    try:
        return _minimum_chart_threshold_increments(
            groups,
            lower,
            capacities,
            remaining,
            target,
            allowance,
            minimum_total=minimum_total,
            work_limit=work,
        )
    except ValueError as error:
        if str(error) == _WORK_ERROR:
            return None
        raise


def _chart_threshold_range(
    score: Callable[[int, int], Fraction],
    chart: int,
    width: int,
    first: Fraction,
    last: Fraction,
) -> tuple[int, int]:
    start = _first_sufficient_index(0, width + 1, lambda k: score(chart, k) <= last)
    stop = _first_sufficient_index(start, width + 1, lambda k: score(chart, k) < first)
    return start, stop


class _ChartThresholdProbeExhausted(Exception):
    """End the optional threshold estimate after its allocation allowance."""


def _chart_threshold_probe_work(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    count_solver: _ChartCountSolver,
    first: Sequence[int],
    last: Sequence[int],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    target: Fraction,
    residual: int,
) -> int | None:
    widths = [min(b - a, residual) for a, b in zip(first, last, strict=True)]
    raw = len(groups) * sum(width + 1 for width, cap in zip(widths, capacities, strict=True) if cap)
    if raw <= _CHART_TRIAL_THRESHOLD_WORK_LIMIT:
        return raw

    totals = [sum(floors) for _, floors in groups]
    work = _CHART_TRIAL_ALLOCATION_WORK_LIMIT

    def allocation(chart: int, extra: int) -> list[int]:
        nonlocal work
        costs, floors = groups[chart]
        additional = first[chart] + extra
        total = totals[chart] + additional
        size = len(floors)
        direct_limit = size * total.bit_length()
        # Bulk gain bisection searches a cubic integer scale, then
        # leaves at most one tail row per face for the marginal heap.
        allocation_work = additional if additional <= direct_limit else 3 * direct_limit + size
        work -= 1 if size == 1 else size + allocation_work
        if work < 0:
            raise _ChartThresholdProbeExhausted
        return [total] if len(floors) == 1 else count_solver(total, floors, costs)

    @lru_cache(maxsize=128)
    def score(chart: int, extra: int) -> Fraction:
        plan = allocation(chart, extra)
        return sum((cost / count for cost, count in zip(groups[chart][0], plan, strict=True)), Fraction(0))

    try:
        smallest = [score(j, width) for j, width in enumerate(widths)]
        bounds = _optimistic_chart_threshold_range(smallest, lower, capacities, remaining, target)
        if bounds is None:
            return 0
        cutoff = _capacity_extra_cutoff(capacities, remaining, residual)
        first_threshold = min(
            score(j, min(width, cutoff)) for j, (width, cap) in enumerate(zip(widths, capacities, strict=True)) if cap
        )
        bounds = max(bounds[0], first_threshold), bounds[1]
        streams: dict[tuple[tuple[tuple[Fraction, int], ...], int, int], int] = {}
        for j, ((costs, local_floors), extra, cap, width) in enumerate(zip(groups, first, capacities, widths, strict=True)):
            if cap:
                key = tuple(sorted(zip(costs, local_floors, strict=True))), extra, width
                streams.setdefault(key, j)
        selected = [(width, j) for (_, _, width), j in streams.items()]
        return _distinct_chart_threshold_work([costs for costs, _ in groups], selected, bounds, score, allocation)
    except _ChartThresholdProbeExhausted:
        return None


def _distinct_chart_threshold_work(
    groups: Sequence[Sequence[Fraction]],
    streams: Sequence[tuple[int, int]],
    bounds: tuple[Fraction, Fraction],
    score: Callable[[int, int], Fraction],
    allocation: Callable[[int, int], Sequence[int]],
) -> int:
    max_thresholds = _CHART_TRIAL_THRESHOLD_WORK_LIMIT // len(groups)
    thresholds: set[Fraction] = set()
    for width, j in streams:
        start, stop = _chart_threshold_range(score, j, width, *bounds)
        if start >= stop:
            continue
        costs = groups[j]
        if not any(costs):
            stop = start + 1
        elif stop - start > max_thresholds:
            # A positive coefficient gives strictly decreasing scores at
            # every subtotal, so this stream already exceeds the cutoff.
            return len(groups) * (max_thresholds + 1)
        plan = allocation(j, start)
        for value in _chart_risk_stream(costs, plan, stop - start - 1):
            thresholds.add(value)
            if len(thresholds) > max_thresholds:
                return len(groups) * len(thresholds)
    return len(groups) * len(thresholds)


def _minimum_window_chart_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    weights: Sequence[Fraction],
    scores: Sequence[Fraction],
    risk: Fraction,
    minimum_total: int,
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
) -> list[int] | None:
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    remaining = 1 - sum(lower, Fraction(0))
    nearby = _near_floor_chart_probe(groups, lower, capacities, remaining, target, minimum_total, allowance)
    if nearby is not None:
        return nearby
    equal_extras = _minimum_independent_chart_increments(groups, [Fraction(1)] * len(groups), target, allowance, fixed_solver)
    if equal_extras is not None:
        plans = [
            count_solver(sum(floors) + extra, floors, costs)
            for (costs, floors), extra in zip(groups, equal_extras, strict=True)
        ]
        if _marginal_chart_profile(groups, plans, lower, upper, target) is not None:
            return equal_extras

    refinement: Iterator[tuple[tuple[Fraction, ...], bool]] | None = None

    def trial_weights() -> Iterator[list[Fraction] | None]:
        nonlocal refinement
        yield _maximizing_chart_weights(scores, lower, capacities, remaining)
        yield _floor_sensitive_chart_weights(groups, lower, upper, target, allowance, fixed_solver)
        costs, floors = zip(*groups, strict=True)
        floor_total = sum(map(sum, floors))
        trials = floor_chart_weight_trials(
            costs, floors, lower, upper, weights, target, floor_total + minimum_total, floor_total + allowance
        )
        relaxed, may_resume = next(trials, ((), False))
        refinement = trials if may_resume else None
        yield list(relaxed) or None

    for focus in trial_weights():
        if focus is None or focus == weights:
            continue
        focused = _fixed_chart_candidate(groups, lower, upper, target, allowance, fixed_solver, weights=focus)
        if focused is None:
            return None
        increments, focused_scores, _ = focused
        focused_risk = _box_upper_risk(focused_scores, lower, capacities, remaining)
        if focused_risk <= target:
            return increments
        if focused_risk < risk:
            weights, scores, risk, minimum_total = focus, focused_scores, focused_risk, sum(increments)
    return _minimum_chart_window_from_profile(
        groups,
        lower,
        upper,
        weights,
        scores,
        risk,
        minimum_total,
        target,
        allowance,
        count_solver,
        fixed_solver,
        refinement=refinement,
    )


def _minimum_chart_window_from_profile(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    weights: Sequence[Fraction],
    scores: Sequence[Fraction],
    risk: Fraction,
    minimum_total: int,
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
    *,
    refinement: Iterator[tuple[tuple[Fraction, ...], bool]] | None = None,
) -> list[int] | None:
    incumbent = _minimum_independent_chart_increments(
        groups, [risk / score for score in scores], target, allowance, fixed_solver
    )
    if incumbent is not None:
        allowance = sum(incumbent) - 1
    if allowance < minimum_total:
        return incumbent
    limited_risks = _optimistic_chart_risks(groups, allowance, count_solver)
    reduced_lo, reduced_hi = _restrict_chart_box_by_risk_ranges(limited_risks, _chart_floor_risks(groups), lower, upper)
    active = [i for i, cap in enumerate(reduced_hi) if cap]
    if len(active) < len(groups):
        selected = _minimum_box_chart_increments(
            [groups[i] for i in active],
            [reduced_lo[i] for i in active],
            [reduced_hi[i] for i in active],
            target,
            allowance,
            count_solver,
            fixed_solver,
        )
        if selected is None:
            return incumbent
        restored = [0] * len(groups)
        for i, extra in zip(active, selected, strict=True):
            restored[i] = extra
        return restored
    return _minimum_chart_window_with_all_active_charts(
        groups,
        lower,
        upper,
        weights,
        minimum_total,
        target,
        allowance,
        count_solver,
        fixed_solver,
        incumbent,
        refinement,
    )


def _minimum_chart_window_with_all_active_charts(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    weights: Sequence[Fraction],
    minimum_total: int,
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
    incumbent: list[int] | None,
    refinement: Iterator[tuple[tuple[Fraction, ...], bool]] | None,
) -> list[int] | None:
    bounds = _chart_marginal_windows(
        groups, weights, lower, upper, minimum_total, target, allowance, count_solver, fixed_solver
    )
    if bounds is None:
        return incumbent
    first, last = bounds
    residual = allowance - sum(first)
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    remaining = 1 - sum(lower, Fraction(0))
    solve = partial(
        _solve_chart_marginal_windows, groups, lower, capacities, remaining, target, allowance, count_solver, incumbent
    )
    if refinement is None or residual < 0:
        return solve(first, last, minimum_total)
    work = _chart_threshold_probe_work(groups, count_solver, first, last, lower, capacities, remaining, target, residual)
    original_exhausted = False
    raw = len(groups) * sum(min(b - a, residual) + 1 for a, b, cap in zip(first, last, capacities, strict=True) if cap)
    # An inconclusive probe can still leave a modest exact search.
    # Try it first unless the raw estimate greatly exceeds a trial.
    try_exact = (
        work <= _CHART_TRIAL_THRESHOLD_WORK_LIMIT if work is not None else raw <= 16 * _CHART_TRIAL_THRESHOLD_WORK_LIMIT
    )
    if try_exact:
        try:
            return solve(first, last, minimum_total)
        except _ChartThresholdWorkExhausted:
            original_exhausted = True

    focus, _ = next(refinement, ((), False))
    if focus and focus != tuple(weights):
        candidate = _fixed_chart_candidate(groups, lower, upper, target, allowance, fixed_solver, weights=list(focus))
        if candidate is None:
            return incumbent
        increments, refined_scores, _ = candidate
        refined_risk = _box_upper_risk(refined_scores, lower, capacities, remaining)
        if refined_risk <= target:
            return increments
        refined_total = sum(increments)
        refined = _chart_marginal_windows(
            groups, focus, lower, upper, refined_total, target, allowance, count_solver, fixed_solver
        )
        if refined is None:
            return incumbent
        intersection = (
            [max(a, b) for a, b in zip(first, refined[0], strict=True)],
            [min(a, b) for a, b in zip(last, refined[1], strict=True)],
            max(minimum_total, refined_total),
        )
        return _finish_chart_window_search(solve, (first, last, minimum_total), original_exhausted, intersection)
    return _finish_chart_window_search(solve, (first, last, minimum_total), original_exhausted)


def _finish_chart_window_search(
    solve: Callable[[Sequence[int], Sequence[int], int], list[int] | None],
    original: tuple[Sequence[int], Sequence[int], int],
    original_exhausted: bool,
    refined: tuple[Sequence[int], Sequence[int], int] | None = None,
) -> list[int] | None:
    if refined is not None and refined != original:
        try:
            return solve(*refined)
        except _ChartThresholdWorkExhausted:
            # The intersection changes the budget sequence. Keep the
            # original search available if it has not been tried yet.
            pass
    if original_exhausted:
        raise _ChartThresholdWorkExhausted(_WORK_ERROR)
    return solve(*original)


def _solve_chart_marginal_windows(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    incumbent: list[int] | None,
    first: Sequence[int],
    last: Sequence[int],
    minimum_total: int,
) -> list[int] | None:
    residual = allowance - sum(first)
    if residual < 0 or any(a > b for a, b in zip(first, last, strict=True)):
        return incumbent
    raised = [
        (costs, count_solver(sum(floors) + extra, floors, costs)) for (costs, floors), extra in zip(groups, first, strict=True)
    ]
    extra_rows = _minimum_chart_threshold_increments(
        raised,
        lower,
        capacities,
        remaining,
        target,
        residual,
        widths=[b - a for a, b in zip(first, last, strict=True)],
        minimum_total=max(0, minimum_total - sum(first)),
    )
    return incumbent if extra_rows is None else [a + b for a, b in zip(first, extra_rows, strict=True)]


def _chart_floor_risks(groups: Sequence[tuple[list[Fraction], list[int]]]) -> list[Fraction]:
    return [sum((cost / n for cost, n in zip(costs, floors, strict=True)), Fraction(0)) for costs, floors in groups]


def _tightened_box_weights(lower: Sequence[Fraction], upper: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    lo_total, hi_total = sum(lower, Fraction(0)), sum(upper, Fraction(0))
    return (
        [max(lo, 1 - hi_total + hi) for lo, hi in zip(lower, upper, strict=True)],
        [min(hi, 1 - lo_total + lo) for lo, hi in zip(lower, upper, strict=True)],
    )


def _restrict_chart_box_by_risk_ranges(
    least_scores: Sequence[Fraction],
    greatest_scores: Sequence[Fraction],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
) -> tuple[list[Fraction], list[Fraction]]:
    capacities = [b - a for a, b in zip(lower, upper, strict=True)]
    remaining = 1 - sum(lower, Fraction(0))

    def score_mass(scores: Sequence[Fraction]) -> tuple[tuple[Fraction, ...], list[Fraction]]:
        values, masses = zip(*sorted(zip(scores, capacities, strict=True)), strict=True)
        return values, list(accumulate(masses, initial=Fraction(0)))

    least_values, least_mass = score_mass(least_scores)
    greatest_values, greatest_mass = score_mass(greatest_scores)
    lo, hi = list(lower), list(upper)
    for i, (a, b) in enumerate(zip(least_scores, greatest_scores, strict=True)):
        better = least_mass[-1] - least_mass[bisect_right(least_values, b)]
        if better >= remaining:
            hi[i] = lo[i]
            continue
        possible = greatest_mass[-1] - greatest_mass[bisect_left(greatest_values, a)]
        if possible <= remaining:
            lo[i] = hi[i]
    return _tightened_box_weights(lo, hi)


def _minimum_chart_increments_at_floors(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
    *,
    original_classes: tuple[list[int], list[int]] | None,
) -> list[int] | None:
    remaining = 1 - sum(lower, Fraction(0))
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    risks = _chart_floor_risks(groups)
    if _box_upper_risk(risks, lower, capacities, remaining) <= target:
        return [0] * len(groups)
    if not allowance:
        return None
    candidate = _fixed_chart_candidate(groups, lower, upper, target, allowance, fixed_solver)
    if candidate is None:
        return None
    increments, scores, weights = candidate
    risk = _box_upper_risk(scores, lower, capacities, remaining)
    if risk <= target:
        return increments
    if len(groups) == 2:
        return _minimum_two_chart_increments(
            groups, lower, upper, target, allowance, count_solver, minimum_total=sum(increments)
        )
    classes = original_classes or _two_chart_classes(groups, lower, upper)
    if classes is not None:
        return _minimum_two_class_increments(
            groups, lower, upper, target, allowance, count_solver, classes=classes, minimum_total=sum(increments)
        )
    if _interchangeable_charts(groups, lower, upper):
        return _minimum_symmetric_chart_increments(groups[0], len(groups), lower[0], upper[0], target, allowance, count_solver)
    if allowance > 512:
        return _minimum_window_chart_increments(
            groups, lower, upper, weights, scores, risk, sum(increments), target, allowance, count_solver, fixed_solver
        )
    return _minimum_chart_threshold_increments(
        groups, lower, capacities, remaining, target, allowance, minimum_total=sum(increments)
    )


def _optimistic_chart_risks(
    groups: Sequence[tuple[list[Fraction], list[int]]], allowance: int, count_solver: _ChartCountSolver
) -> list[Fraction]:
    optimistic = []
    for costs, floors in groups:
        counts = count_solver(sum(floors) + allowance, floors, costs)
        optimistic.append(sum((cost / count for cost, count in zip(costs, counts, strict=True)), Fraction(0)))
    return optimistic


def _minimum_general_chart_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
) -> list[int] | None:
    remaining = 1 - sum(lower, Fraction(0))
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    optimistic = _optimistic_chart_risks(groups, allowance, count_solver)
    if _box_upper_risk(optimistic, lower, capacities, remaining) > target:
        return None
    maximum_weights = [min(hi, lo + remaining) for lo, hi in zip(lower, upper, strict=True)]
    mandatory = _minimum_independent_chart_increments(groups, maximum_weights, target, allowance, fixed_solver)
    if mandatory is None:
        return None
    # An optimal local allocation consumes the greatest marginal decreases
    # up to ties. Starting from those counts preserves every later score.
    raised_groups = [
        (costs, count_solver(sum(floors) + extra, floors, costs))
        for (costs, floors), extra in zip(groups, mandatory, strict=True)
    ]
    forced = sum(mandatory)
    residual = allowance - forced
    if forced:
        optimistic = _optimistic_chart_risks(raised_groups, residual, count_solver)
        if _box_upper_risk(optimistic, lower, capacities, remaining) > target:
            return None
    lower, upper = _restrict_chart_box_by_risk_ranges(optimistic, _chart_floor_risks(raised_groups), lower, upper)
    active = [i for i, high in enumerate(upper) if high]
    kept_groups = [raised_groups[i] for i in active]
    lo, hi = [lower[i] for i in active], [upper[i] for i in active]
    fixed = lo if sum(lo) == 1 else hi if sum(hi) == 1 else None
    if fixed is not None:
        candidate = _fixed_chart_candidate(kept_groups, lo, hi, target, residual, fixed_solver, weights=fixed)
        additional = None if candidate is None else candidate[0]
    else:
        # Tied last marginals can change the face counts without changing later scores.
        original_classes = _two_chart_classes([groups[i] for i in active], lo, hi) if len(active) > 2 else None
        if original_classes is not None and any(
            len({mandatory[active[i]] for i in indices}) > 1 for indices in original_classes
        ):
            original_classes = None
        additional = _minimum_chart_increments_at_floors(
            kept_groups, lo, hi, target, residual, count_solver, fixed_solver, original_classes=original_classes
        )
    if additional is None:
        return None
    for i, more in zip(active, additional, strict=True):
        mandatory[i] += more
    return mandatory


def _minimum_box_chart_increments(
    groups: Sequence[tuple[list[Fraction], list[int]]],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    count_solver: _ChartCountSolver,
    fixed_solver: _FixedPointSolver,
) -> list[int] | None:
    """Return the optimal number of extra rows per disjoint chart."""
    remaining = 1 - sum(lower, Fraction(0))
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    floor_risks = _chart_floor_risks(groups)
    if _box_upper_risk(floor_risks, lower, capacities, remaining) <= target:
        return [0] * len(groups)
    if not allowance:
        return None
    uniform_count = ceil(max(sum(group) for group, _ in groups) / target)
    allowance = min(allowance, sum(max(0, uniform_count - floor) for _, group in groups for floor in group))
    if _interchangeable_charts(groups, lower, upper):
        return _minimum_symmetric_chart_increments(groups[0], len(groups), lower[0], upper[0], target, allowance, count_solver)
    return _minimum_general_chart_increments(groups, lower, upper, target, allowance, count_solver, fixed_solver)
