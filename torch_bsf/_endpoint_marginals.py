"""Find robust allocations among the exact tied marginals of a mixture."""

from bisect import bisect_right
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import accumulate
from typing import TypeVar

_EndpointCounts = TypeVar("_EndpointCounts", bound=Sequence[int])


def _select_tied_gains(
    gains: list[tuple[Fraction, Fraction, int]],
    size: int,
    needed_first: Fraction,
    needed_second: Fraction,
) -> tuple[int, ...] | None:
    # Equal mixture gains put the two endpoint gains in opposite orders.
    # Break ties by the second gain to include either pure endpoint mixture.
    gains.sort(key=lambda gain: (gain[0], -gain[1]))
    keys = [(a, -b) for a, b, _ in gains]
    zero = Fraction(0)
    first = list(accumulate((a for a, _, _ in gains), initial=zero))
    second = list(accumulate((b for _, b, _ in gains), initial=zero))
    stop = len(gains)
    pending: list[tuple[int, int, Fraction, Fraction, tuple[range, ...]]] = [(0, size, needed_first, needed_second, ())]
    while pending:
        start, take, need_a, need_b, selected = pending.pop()
        early, late = start + take, stop - take
        best_a = first[stop] - first[late]
        best_b = second[early] - second[start]
        if best_a < need_a or best_b < need_b:
            continue
        if first[early] - first[start] >= need_a:
            selected = (*selected, range(start, early))
        elif second[stop] - second[late] >= need_b:
            selected = (*selected, range(late, stop))
        else:
            # Equal pairs are interchangeable. Explore their multiplicity,
            # and keep only one representative for each multiplicity.
            end = bisect_right(keys, keys[start], lo=start + 1)
            minimum = max(0, take - (stop - end))
            maximum = min(take, end - start)
            for used in range(minimum, maximum + 1):
                cut = start + used
                pending.append(
                    (
                        end,
                        take - used,
                        need_a - (first[cut] - first[start]),
                        need_b - (second[cut] - second[start]),
                        (*selected, range(start, cut)) if used else selected,
                    )
                )
            continue
        return tuple(gains[i][2] for positions in selected for i in positions)
    return None


def _tied_endpoint_counts(
    fixed: Sequence[Fraction],
    first: Sequence[Fraction],
    second: Sequence[Fraction],
    floors: Sequence[int],
    witness: Sequence[int],
    target: Fraction,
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
    selected = _select_tied_gains(gains, sum(witness) - sum(base), needed_first, needed_second)
    if selected is None:
        return None
    for i in selected:
        base[i] += 1
    return base


def _minimum_counts_near_mixture_bound(
    fixed: Sequence[Fraction],
    floors: Sequence[int],
    witness: Sequence[int],
    target: Fraction,
    allowance: int,
    solve: Callable[[list[int], int], _EndpointCounts | None],
    feasible_at: Callable[[int], _EndpointCounts | None],
) -> _EndpointCounts | None:
    """Use the mixture's supporting line to raise necessary fitting floors."""
    budget = sum(witness)
    maximum = sum(floors) + allowance
    cutoff = min(
        (cost / ((n - 1) * n) for cost, n, floor in zip(fixed, witness, floors, strict=True) if n > floor),
    )
    risk = sum((cost / n for cost, n in zip(fixed, witness, strict=True)), Fraction(0))

    def lowest_count(cost: Fraction, n: int, floor: int, slack: Fraction) -> int:
        low, high = floor, n
        while low < high:
            middle = (low + high) // 2
            excess = cost / middle - cost / n + cutoff * (middle - n)
            if excess <= slack:
                high = middle
            else:
                low = middle + 1
        return low

    cap = budget
    infeasible = budget - 1
    while True:
        candidate = feasible_at(cap)
        if candidate is not None and cap == infeasible + 1:
            return candidate
        limit = cap - int(candidate is not None)
        slack = target - risk + cutoff * (limit - budget)
        raised = [lowest_count(cost, n, floor, slack) for cost, n, floor in zip(fixed, witness, floors, strict=True)]
        result = solve(raised, limit - sum(raised))
        if result is not None or candidate is not None:
            return result if result is not None else candidate
        if cap == maximum:
            return None
        infeasible = cap
        cap = min(maximum, max(cap + 1, budget + 2 * (cap - budget)))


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

    low, high = 0, maximum
    while low < high:
        middle = (low + high) // 2
        if risk(middle) <= risk(middle + 1):
            high = middle
        else:
            low = middle + 1
    return low, risk(low)


def _endpoint_transfer_counts(
    first: Sequence[Fraction],
    second: Sequence[Fraction],
    floors: Sequence[int],
    counts: list[int],
    target: Fraction,
) -> list[int] | None:
    """Minimize the endpoint maximum along each fixed-total row transfer."""
    risk_first = sum((cost / n for cost, n in zip(first, counts, strict=True)), Fraction(0))
    risk_second = sum((cost / n for cost, n in zip(second, counts, strict=True)), Fraction(0))
    if max(risk_first, risk_second) <= target:
        return counts
    support = [i for i, (a, b) in enumerate(zip(first, second, strict=True)) if a or b]
    for i in support:
        donor = counts[i]
        maximum = donor - floors[i]
        if not maximum:
            continue
        for j in support:
            if i == j:
                continue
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
