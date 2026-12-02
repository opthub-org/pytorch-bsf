"""Find robust allocations among the exact tied marginals of a mixture."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from functools import lru_cache, partial
from heapq import nlargest
from itertools import accumulate
from math import ceil, floor, gcd, lcm
from typing import TypeVar

_EndpointCounts = TypeVar("_EndpointCounts", bound=Sequence[int])
_ENDPOINT_TRANSFER_WORK_LIMIT = 1 << 15
_SliceChoice = tuple[int, int, int, Fraction, Fraction, Fraction]


def _rational_lattice_intersects(values: Sequence[Fraction], total: int, lower: Fraction, upper: Fraction) -> bool:
    base = values[0]
    origin = total * base
    denominators = lcm(*(value.denominator for value in values))
    scaled_base = int(base * denominators)
    stride = Fraction(gcd(*(int(value * denominators) - scaled_base for value in values)), denominators)
    if not stride:
        return lower <= origin <= upper
    return origin + stride * ceil((lower - origin) / stride) <= upper


def _endpoint_tangent_lattice_allows(
    profiles: Sequence[Sequence[Fraction]],
    reference: Sequence[int],
    floors: Sequence[int],
    budget: int,
    target: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> bool:
    if charge is not None:
        charge(sum(map(len, profiles)))
    first, second = ([cost / n**2 for cost, n in zip(row, reference, strict=True)] for row in profiles)
    rows = budget - sum(reference)
    free = budget - sum(floors)

    def residual_bound(errors: Sequence[Fraction]) -> Fraction:
        return free * max(errors) + sum((e * (p - n) for e, p, n in zip(errors, floors, reference, strict=True)), Fraction(0))

    def allows(source: list[Fraction], other: list[Fraction]) -> bool:
        low = min(range(len(source)), key=source.__getitem__)
        high = max(range(len(source)), key=source.__getitem__)
        needed = sum((a * n for a, n in zip(source, reference, strict=True)), Fraction(0)) - target
        base, spread = source[low], source[high] - source[low]
        if not spread:
            return base * rows >= needed
        ratio = (other[low] - other[high]) / spread
        if ratio <= 0:
            return True
        intercept = ratio * base + other[low]
        required_other = sum((b * n for b, n in zip(other, reference, strict=True)), Fraction(0)) - target
        coarse = [base + spread * ((value - base) / spread).limit_denominator(1024) for value in source]
        for slopes in (source,) if source == coarse else (source, coarse):
            first_error = [a - v for a, v in zip(source, slopes, strict=True)]
            other_error = [ratio * v + b - intercept for v, b in zip(slopes, other, strict=True)]
            lower = needed - residual_bound(first_error)
            upper = (intercept * rows + residual_bound(other_error) - required_other) / ratio
            if upper - lower < spread and not _rational_lattice_intersects(slopes, rows, lower, upper):
                return False
        return True

    return allows(first, second) and allows(second, first)


def _tied_residue_can_meet_targets(
    gains: Sequence[tuple[Fraction, Fraction, int]], size: int, needed_first: Fraction, needed_second: Fraction
) -> bool:
    first, second, _ = gains[0]
    last_first, last_second, _ = gains[-1]
    if first == last_first or second == last_second:
        return True
    # All pairs have the same mixture gain, so the second target gives
    # an upper bound on the sum of first-endpoint gains.
    upper = size * first + (size * second - needed_second) * (last_first - first) / (second - last_second)
    if upper < needed_first:
        return False
    if upper - needed_first >= last_first - first:
        return True
    return _rational_lattice_intersects([a for a, _, _ in gains], size, needed_first, upper)


def _select_tied_gains(
    gains: list[tuple[Fraction, Fraction, int]],
    size: int,
    needed_first: Fraction,
    needed_second: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, ...] | None:
    # Equal mixture gains put the two endpoint gains in opposite orders.
    # Break ties by the second gain to include either pure endpoint mixture.
    gains.sort(key=lambda gain: (gain[0], -gain[1]))
    keys = [(a, -b) for a, b, _ in gains]
    zero = Fraction(0)
    first = list(accumulate((a for a, _, _ in gains), initial=zero))
    second = list(accumulate((b for _, b, _ in gains), initial=zero))
    pending: list[tuple[int, int, int, Fraction, Fraction, tuple[range, ...]]] = [
        (0, len(gains), size, needed_first, needed_second, ())
    ]
    visited: set[tuple[int, int, int, Fraction, Fraction]] = set()
    while pending:
        start, stop, take, need_a, need_b, selected = pending.pop()
        if charge is not None:
            charge(max(1, stop - start))
        state = (start, stop, take, need_a, need_b)
        if state in visited:
            continue
        visited.add(state)
        early, late = start + take, stop - take
        best_a = first[stop] - first[late]
        best_b = second[early] - second[start]
        if best_a < need_a or best_b < need_b:
            continue
        if first[early] - first[start] >= need_a:
            return tuple(gains[i][2] for positions in (*selected, range(start, early)) for i in positions)
        if second[stop] - second[late] >= need_b:
            return tuple(gains[i][2] for positions in (*selected, range(late, stop)) for i in positions)
        if not _tied_residue_can_meet_targets(gains[start:stop], take, need_a, need_b):
            continue

        # Consider the most separated extreme pair first. Each equal
        # pair is interchangeable and needs only one representative.
        left = bisect_right(keys, keys[start], lo=start + 1, hi=stop)
        right = bisect_left(keys, keys[stop - 1], lo=start, hi=stop - 1)
        if gains[left][0] - gains[start][0] >= gains[stop - 1][0] - gains[right - 1][0]:
            begin, end, stay_from, stay_until = start, left, left, stop
        else:
            begin, end, stay_from, stay_until = right, stop, start, right
        minimum = max(0, take - (stay_until - stay_from))
        maximum = min(take, end - begin)
        for used in range(minimum, maximum + 1):
            cut = begin + used
            pending.append(
                (
                    stay_from,
                    stay_until,
                    take - used,
                    need_a - (first[cut] - first[begin]),
                    need_b - (second[cut] - second[begin]),
                    (*selected, range(begin, cut)) if used else selected,
                )
            )
    return None


def _tied_endpoint_counts(
    fixed: Sequence[Fraction],
    first: Sequence[Fraction],
    second: Sequence[Fraction],
    floors: Sequence[int],
    witness: Sequence[int],
    target: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    """Check all marginal optima at the witness budget for endpoint feasibility."""
    used = [
        (cost / ((count - 1) * count), i)
        for i, (cost, count, floor) in enumerate(zip(fixed, witness, floors, strict=True))
        if count > floor
    ]
    zero = Fraction(0)
    cutoff = min((gain for gain, _ in used), default=zero)
    if not cutoff:
        return None
    base = list(witness)
    for gain, i in used:
        if gain == cutoff:
            base[i] -= 1
    gains = []
    for i, (cost, count) in enumerate(zip(fixed, base, strict=True)):
        denominator = count * (count + 1)
        if cost / denominator == cutoff:
            gains.append((first[i] / denominator, second[i] / denominator, i))
    needed_first = sum((cost / count for cost, count in zip(first, base, strict=True)), zero) - target
    needed_second = sum((cost / count for cost, count in zip(second, base, strict=True)), zero) - target
    selected = _select_tied_gains(gains, sum(witness) - sum(base), needed_first, needed_second, charge=charge)
    if selected is None:
        return None
    for i in selected:
        base[i] += 1
    return base


def _endpoint_linear_floors(
    profiles: Sequence[Sequence[Fraction]],
    witness: Sequence[int],
    lower: list[int],
    budget: int,
    target: Fraction,
) -> list[int] | None:
    """Restrict a fixed-total slice with rational tangent inequalities."""
    initial_extra = budget - sum(lower)
    upper = [initial_extra + n for n in lower]
    for profile in profiles:
        slopes = [cost / n**2 for cost, n in zip(profile, witness, strict=True)]
        total = sum(lower)
        extra = budget - total
        required = (
            sum(
                (gain * (2 * n - minimum) for gain, n, minimum in zip(slopes, witness, lower, strict=True)),
                Fraction(0),
            )
            - target
        )
        strongest, other = nlargest(2, range(len(slopes)), key=slopes.__getitem__)
        if required > slopes[strongest] * extra:
            return None
        for i, slope in enumerate(slopes):
            alternative = slopes[strongest if i != strongest else other]
            difference = slope - alternative
            gap = required - alternative * extra
            if difference > 0:
                lower[i] += max(0, ceil(gap / difference))
            elif difference < 0:
                upper[i] = min(upper[i], lower[i] + floor(gap / difference))
        if sum(lower) > budget or sum(upper) < budget or any(a > b for a, b in zip(lower, upper, strict=True)):
            return None
    return lower


def _minimum_counts_near_mixture_bound(
    fixed: Sequence[Fraction],
    profiles: Sequence[Sequence[Fraction]],
    tangent_reference: Sequence[int],
    floors: Sequence[int],
    witness: Sequence[int],
    target: Fraction,
    allowance: int,
    solve: Callable[[list[int], int], _EndpointCounts | None],
    feasible_at: Callable[[int], _EndpointCounts | None],
    charge: Callable[[int], None],
) -> _EndpointCounts | None:
    """Use the mixture's supporting line to raise necessary fitting floors."""
    budget = sum(witness)
    maximum = sum(floors) + allowance
    profile_size = sum(map(len, profiles))
    charge(len(fixed))
    cutoff = min(
        (cost / ((n - 1) * n) for cost, n, floor in zip(fixed, witness, floors, strict=True) if n > floor),
    )
    risk = sum((cost / n for cost, n in zip(fixed, witness, strict=True)), Fraction(0))

    tangent_allows = partial(
        _endpoint_tangent_lattice_allows, profiles, tangent_reference, floors, target=target, charge=charge
    )

    def lowest_count(cost: Fraction, n: int, floor: int, slack: Fraction) -> int:
        low, high = floor, n
        while low < high:
            charge(1)
            middle = (low + high) // 2
            excess = cost / middle - cost / n + cutoff * (middle - n)
            if excess <= slack:
                high = middle
            else:
                low = middle + 1
        return low

    def tangent_floors(limit: int) -> list[int] | None:
        slack = target - risk + cutoff * (limit - budget)
        raised = [lowest_count(cost, n, floor, slack) for cost, n, floor in zip(fixed, witness, floors, strict=True)]
        charge(profile_size)
        return _endpoint_linear_floors(profiles, witness, raised, limit, target)

    if risk == target and budget == maximum:
        return None
    cap = budget + int(risk == target)
    infeasible = cap - 1
    while True:
        allowed = tangent_allows(cap)
        candidate = feasible_at(cap) if allowed else None
        if candidate is not None and cap == infeasible + 1:
            return candidate
        limit = cap - int(candidate is not None)
        floors_in_window = tangent_floors(limit) if allowed and (limit == cap or tangent_allows(limit)) else None
        result = None if floors_in_window is None else solve(floors_in_window, limit - sum(floors_in_window))
        if result is not None or candidate is not None:
            return result if result is not None else candidate
        if cap == maximum:
            return None
        infeasible = cap
        cap = min(maximum, max(cap + 1, budget + 2 * (cap - budget)))


def _minimum_convex_count(low: int, high: int, objective: Callable[[int], Fraction]) -> int:
    while low < high:
        middle = (low + high) // 2
        if objective(middle) <= objective(middle + 1):
            high = middle
        else:
            low = middle + 1
    return low


def _best_group_split(
    profiles: tuple[Sequence[Fraction], Sequence[Fraction]],
    indices: tuple[int, int],
    bounds: tuple[int, int],
    budget: int,
    prefix: tuple[Fraction, Fraction],
    target: Fraction,
    score: Callable[[int, int], Fraction],
) -> int | None:
    i, j = indices

    def risk(count: int) -> Fraction:
        a, b = score(i, count), score(j, budget - count)
        return max(base + row[i] * a + row[j] * b for base, row in zip(prefix, profiles, strict=True))

    first = _minimum_convex_count(*bounds, risk)
    return first if risk(first) <= target else None


def _centered_counts(low: int, high: int, reference: int) -> Iterator[int]:
    center = min(high, max(low, reference))
    yield center
    for step in range(1, max(center - low, high - center) + 1):
        if center - step >= low:
            yield center - step
        if center + step <= high:
            yield center + step


def _best_endpoint_transfer(
    donor: int,
    recipient: int,
    maximum: int,
    first: tuple[Fraction, Fraction, Fraction],
    second: tuple[Fraction, Fraction, Fraction],
) -> tuple[int, Fraction]:
    def risk(rows: int) -> Fraction:
        away_count, back_count = donor - rows, recipient + rows
        return max(
            first[0] + first[1] / away_count + first[2] / back_count,
            second[0] + second[1] / away_count + second[2] / back_count,
        )

    rows = _minimum_convex_count(0, maximum, risk)
    return rows, risk(rows)


def _endpoint_transfer_counts(
    first: Sequence[Fraction],
    second: Sequence[Fraction],
    floors: Sequence[int],
    counts: list[int],
    target: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    """Minimize the endpoint maximum along each fixed-total row transfer."""
    risk_first = sum((cost / n for cost, n in zip(first, counts, strict=True)), Fraction(0))
    risk_second = sum((cost / n for cost, n in zip(second, counts, strict=True)), Fraction(0))
    if max(risk_first, risk_second) <= target:
        return counts
    representatives: dict[tuple[Fraction, Fraction, int, int], int] = {}
    for i, (a, b, count, minimum) in enumerate(zip(first, second, counts, floors, strict=True)):
        if a or b:
            representatives.setdefault((a, b, count, minimum), i)
    support = representatives.values()
    work = _ENDPOINT_TRANSFER_WORK_LIMIT
    spend = charge or (lambda _: None)
    for i in support:
        donor = counts[i]
        maximum = donor - floors[i]
        if not maximum:
            continue
        for j in support:
            if i == j:
                continue
            units = 2 * maximum.bit_length() + 1
            work -= units
            if work < 0:
                return None
            spend(units)
            recipient = counts[j]
            away = risk_first - first[i] / donor - first[j] / recipient
            back = risk_second - second[i] / donor - second[j] / recipient

            rows, achieved = _best_endpoint_transfer(
                donor,
                recipient,
                maximum,
                (away, first[i], first[j]),
                (back, second[i], second[j]),
            )
            if achieved <= target:
                counts[i] -= rows
                counts[j] += rows
                return counts
    return None


def _endpoint_count_window(
    excess: Callable[[int, int], Fraction], i: int, reference: int, low: int, high: int, available: Fraction
) -> tuple[int, int]:
    pivot = min(high, max(low, reference))
    lo, hi = low, pivot
    while lo < hi:
        mid = (lo + hi) // 2
        if excess(i, mid) <= available:
            hi = mid
        else:
            lo = mid + 1
    first = lo
    lo, hi = pivot, high
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if excess(i, mid) <= available:
            lo = mid
        else:
            hi = mid - 1
    return first, lo


def _balanced_endpoint_group(floors: Sequence[int], total: int, charge: Callable[[int], None] | None = None) -> list[int]:
    spend = charge or (lambda _: None)
    spend(len(floors))
    high = total // len(floors)
    low = high if high >= max(floors) else min(floors)
    while low < high:
        spend(len(floors))
        middle = (low + high + 1) // 2
        if sum(max(n, middle) for n in floors) <= total:
            low = middle
        else:
            high = middle - 1
    counts = [max(n, low) for n in floors]
    extra = total - sum(counts)
    for i, count in enumerate(counts):
        if not extra:
            break
        if count == low:
            counts[i] += 1
            extra -= 1
    return counts


def _endpoint_slice_charger(work: int) -> Callable[[int], None]:
    def charge(units: int) -> None:
        nonlocal work
        work -= units
        if work < 0:
            raise ValueError("The bounded robust target search exceeds its work limit.")

    return charge


def _mixture_slice_counts(
    fixed: Sequence[Fraction],
    profiles: tuple[Sequence[Fraction], Sequence[Fraction]],
    floors: list[int],
    optimum: list[int],
    target: Fraction,
    allocate: Callable[[int, list[int], Sequence[Fraction]], list[int]],
    charge: Callable[[int], None],
    *,
    meter_probes: bool = True,
) -> list[int] | None:
    """Search fixed-total endpoint designs within the exact mixture loss."""
    spend = charge if meter_probes else (lambda _: None)
    spend(len(fixed))
    scales = []
    groups: dict[tuple[Fraction, Fraction, Fraction], list[int]] = {}
    for i, (mixed, first, second) in enumerate(zip(fixed, *profiles, strict=True)):
        scale = (first + second) or Fraction(1)
        key = (mixed / scale, first / scale, second / scale)
        scales.append(scale)
        groups.setdefault(key, []).append(i)
    keys, positions = list(groups), list(groups.values())
    group_floors = [[floors[i] for i in group] for group in positions]
    group_scales = [[scales[i] for i in group] for group in positions]
    uniform = [len(set(local)) == 1 for local in group_scales]
    mixture, group_first, group_second = tuple(zip(*keys, strict=True))
    reference = [sum(optimum[i] for i in group) for group in positions]
    price = max(cost / (n * (n + 1)) for cost, n in zip(fixed, optimum, strict=True))

    def local_plan(i: int, total: int) -> list[int]:
        minimum = group_floors[i]
        if len(minimum) == 1:
            return [total]
        if uniform[i]:
            return _balanced_endpoint_group(minimum, total, spend)
        spend(len(minimum))
        return allocate(total, minimum, group_scales[i])

    @lru_cache(maxsize=4096)
    def local_score(i: int, total: int) -> Fraction:
        if len(positions[i]) == 1:
            return group_scales[i][0] / total
        return sum((cost / n for cost, n in zip(group_scales[i], local_plan(i, total), strict=True)), Fraction(0))

    totals = _mixture_group_totals(
        mixture,
        (group_first, group_second),
        list(map(sum, group_floors)),
        reference,
        target,
        price,
        local_score,
        charge,
        meter_probes=meter_probes,
    )
    if totals is None:
        return None
    counts = optimum.copy()
    for i, (group, total) in enumerate(zip(positions, totals, strict=True)):
        for face, count in zip(group, local_plan(i, total), strict=True):
            counts[face] = count
    return counts


_AffineTail = tuple[Fraction, list[int], list[Fraction], list[Fraction]]


def _endpoint_tail_tangent(
    profiles: tuple[Sequence[Fraction], Sequence[Fraction]],
    bounds: Sequence[tuple[int, int]],
    order: Sequence[int],
    reference: Sequence[int],
    score: Callable[[int, int], Fraction],
    charge: Callable[[int], None],
) -> Callable[[int, int], tuple[Fraction, Fraction]]:
    reference_scores = [score(i, n) for i, n in enumerate(reference)]
    prices = [value - score(i, n + 1) for i, (n, value) in enumerate(zip(reference, reference_scores, strict=True))]
    zero = Fraction(0)

    def row_tail(row: Sequence[Fraction], depth: int) -> _AffineTail:
        indices = order[depth:]
        terms = [(row[i] * prices[i], bounds[i][1] - bounds[i][0]) for i in indices]
        ordered = sorted(((gain, width) for gain, width in terms if width), reverse=True)
        constant = sum((row[i] * (reference_scores[i] + prices[i] * (reference[i] - bounds[i][0])) for i in indices), zero)
        counts = list(accumulate((width for _, width in ordered), initial=0))
        gains = list(accumulate((gain * width for gain, width in ordered), initial=zero))
        slopes = [gain for gain, _ in ordered]
        slopes.append(zero)
        return constant, counts, gains, slopes

    @lru_cache(maxsize=64)
    def tail(depth: int) -> tuple[int, _AffineTail, _AffineTail]:
        size = len(order) - depth
        charge(2 * size * (1 + max(0, size - 1).bit_length()))
        reserved = sum(bounds[i][0] for i in order[depth:])
        return reserved, row_tail(profiles[0], depth), row_tail(profiles[1], depth)

    def estimate(depth: int, total: int) -> tuple[Fraction, Fraction]:
        reserved, first, second = tail(depth)
        extra = total - reserved

        def risk(terms: _AffineTail) -> Fraction:
            constant, counts, gains, slopes = terms
            stop = bisect_right(counts, extra) - 1
            return constant - gains[stop] - slopes[stop] * (extra - counts[stop])

        return risk(first), risk(second)

    return estimate


def _tight_endpoint_group_choices(
    start: int,
    stop: int,
    i: int,
    tail: int,
    remaining: int,
    prefix: tuple[Fraction, Fraction],
    profiles: tuple[Sequence[Fraction], Sequence[Fraction]],
    order: Sequence[int],
    score: Callable[[int, int], Fraction],
    estimate: Callable[[int, int], tuple[Fraction, Fraction]],
    target: Fraction,
) -> tuple[int, int] | None:
    if tail == len(order) - 1:
        count = _best_group_split(profiles, (i, order[tail]), (start, stop), remaining, prefix, target, score)
        return None if count is None else (count, count)
    if stop - start <= 8 or tail == len(order):
        return start, stop

    def lower_risk(count: int) -> Fraction:
        local = score(i, count)
        risks = estimate(tail, remaining - count)
        return max(a + b[i] * local + c for a, b, c in zip(prefix, profiles, risks, strict=True))

    pivot = _minimum_convex_count(start, stop, lower_risk)
    if lower_risk(pivot) > target:
        return None

    def bound(_: int, count: int) -> Fraction:
        return lower_risk(count)

    return _endpoint_count_window(bound, i, pivot, start, stop, target)


def _mixture_group_totals(
    fixed: Sequence[Fraction],
    profiles: tuple[Sequence[Fraction], Sequence[Fraction]],
    floors: list[int],
    optimum: list[int],
    target: Fraction,
    price: Fraction,
    evaluate: Callable[[int, int], Fraction],
    charge: Callable[[int], None],
    *,
    meter_probes: bool = True,
) -> list[int] | None:
    spend = charge if meter_probes else (lambda _: None)

    def score(i: int, count: int) -> Fraction:
        spend(1)
        return evaluate(i, count)

    budget = sum(optimum)
    if len(floors) == 2:
        first_total = _best_group_split(
            profiles, (0, 1), (floors[0], budget - floors[1]), budget, (Fraction(0), Fraction(0)), target, score
        )
        return None if first_total is None else [first_total, budget - first_total]
    at_reference = [score(i, n) for i, n in enumerate(optimum)]
    slack = target - sum((cost * value for cost, value in zip(fixed, at_reference, strict=True)), Fraction(0))
    if slack < 0:
        return None

    def excess(i: int, count: int) -> Fraction:
        return fixed[i] * (score(i, count) - at_reference[i]) + price * (count - optimum[i])

    free = budget - sum(floors)
    bounds = [_endpoint_count_window(excess, i, optimum[i], n, n + free, slack) for i, n in enumerate(floors)]
    spend(len(floors) * (len(floors) - 1).bit_length())
    order = sorted(range(len(floors)), key=lambda i: bounds[i][1] - bounds[i][0])
    lows = list(reversed(list(accumulate((bounds[i][0] for i in reversed(order)), initial=0))))
    highs = list(reversed(list(accumulate((bounds[i][1] for i in reversed(order)), initial=0))))
    first, second = profiles
    zero = Fraction(0)
    tail_first = list(reversed(list(accumulate((first[i] * score(i, bounds[i][1]) for i in reversed(order)), initial=zero))))
    tail_second = list(reversed(list(accumulate((second[i] * score(i, bounds[i][1]) for i in reversed(order)), initial=zero))))

    estimate = _endpoint_tail_tangent(profiles, bounds, order, optimum, score, spend)

    def choices(depth: int, remaining: int, available: Fraction, risk_a: Fraction, risk_b: Fraction) -> Iterator[_SliceChoice]:
        i = order[depth]
        tail = depth + 1
        first_count = max(bounds[i][0], remaining - highs[tail])
        last_count = min(bounds[i][1], remaining - lows[tail])
        if first_count > last_count:
            return
        start, stop = _endpoint_count_window(excess, i, optimum[i], first_count, last_count, available)
        narrowed = _tight_endpoint_group_choices(
            start, stop, i, tail, remaining, (risk_a, risk_b), profiles, order, score, estimate, target
        )
        if narrowed is None:
            return
        start, stop = narrowed
        for count in _centered_counts(start, stop, optimum[i]):
            loss = excess(i, count)
            local = score(i, count)
            a, b = risk_a + first[i] * local, risk_b + second[i] * local
            yield i, count, remaining - count, available - loss, a, b

    return _visit_endpoint_slices(choices, optimum, slack, target, tail_first, tail_second, charge)


def _visit_endpoint_slices(
    choices: Callable[[int, int, Fraction, Fraction, Fraction], Iterator[_SliceChoice]],
    optimum: list[int],
    slack: Fraction,
    target: Fraction,
    tail_first: Sequence[Fraction],
    tail_second: Sequence[Fraction],
    charge: Callable[[int], None],
) -> list[int] | None:
    counts = optimum.copy()
    zero = Fraction(0)
    pending = [choices(0, sum(optimum), slack, zero, zero)]
    while pending:
        choice = next(pending[-1], None)
        if choice is None:
            pending.pop()
            continue
        charge(1)
        i, count, remaining, available, a, b = choice
        tail = len(pending)
        if available < 0 or a + tail_first[tail] > target or b + tail_second[tail] > target:
            continue
        counts[i] = count
        if tail == len(optimum):
            return counts
        pending.append(choices(tail, remaining, available, a, b))
    return None
