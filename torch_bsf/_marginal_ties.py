"""Minimize distinct row counts among unrestricted marginal optima."""

from collections import Counter, deque
from collections.abc import Sequence
from fractions import Fraction

_CostRow = list[int | None]
_ParentRow = list[tuple[int, int] | None]
_TIE_STATE_LIMIT = 1 << 18


def _add_range(
    previous: _CostRow,
    row: _CostRow,
    parents: _ParentRow,
    incoming: int,
    low: int,
    high: int,
    penalty: int,
) -> None:
    """Take a constant-cost transition over a range of numbers of raised faces."""
    window: deque[tuple[int, int]] = deque()
    for total in range(low, len(row)):
        newest = total - low
        cost = previous[newest]
        if cost is not None:
            while window and window[-1][1] >= cost:
                window.pop()
            window.append((newest, cost))
        while window and window[0][0] < total - high:
            window.popleft()
        if window:
            start, cost = window[0]
            candidate = cost + penalty
            incumbent = row[total]
            if incumbent is None or candidate < incumbent:
                row[total] = candidate
                parents[total] = start, incoming


def _tie_class_choices(counts: list[int], eligible: list[bool], to_raise: int) -> dict[int, int] | None:
    sizes = sorted(Counter(counts).items())
    if len(sizes) * (to_raise + 1) > _TIE_STATE_LIMIT:
        return None
    caps = Counter(count for count, allowed in zip(counts, eligible, strict=True) if allowed)
    previous: list[_CostRow] = [[0] + [None] * to_raise, [None] * (to_raise + 1)]
    history: list[list[_ParentRow]] = []
    previous_count = -1
    for count, faces in sizes:
        adjacent = count == previous_count + 1
        row: list[_CostRow] = [[None] * (to_raise + 1) for _ in range(2)]
        parents: list[_ParentRow] = [[None] * (to_raise + 1) for _ in range(2)]
        cap = caps[count]
        for incoming in range(2):
            skipped_count = int(incoming and not adjacent)
            _add_range(previous[incoming], row[0], parents[0], incoming, 0, 0, skipped_count + 1)
            partial = min(cap, faces - 1)
            if partial:
                _add_range(previous[incoming], row[1], parents[1], incoming, 1, partial, skipped_count + 1)
            if cap == faces:
                penalty = skipped_count + int(incoming and adjacent)
                _add_range(previous[incoming], row[1], parents[1], incoming, faces, faces, penalty)
        previous = row
        history.append(parents)
        previous_count = count

    _, outgoing = min((cost + flag, flag) for flag, row in enumerate(previous) if (cost := row[to_raise]) is not None)
    choices = {}
    remaining = to_raise
    for (count, _), parents in zip(reversed(sizes), reversed(history), strict=True):
        parent = parents[outgoing][remaining]
        assert parent is not None
        start, outgoing = parent
        choices[count] = remaining - start
        remaining = start
    return choices


def _minimum_distinct_marginal_optimum(
    coefficients: Sequence[Fraction], floors: Sequence[int], optimum: list[int]
) -> list[int] | None:
    """Reassign tied gains to minimize distinct counts without increasing risk."""
    if not any(coefficients):
        return None
    budget = sum(optimum)
    if budget == sum(floors):
        return optimum.copy()
    cutoff = min(
        cost / ((count - 1) * count) for cost, count, floor in zip(coefficients, optimum, floors, strict=True) if count > floor
    )
    base = [
        count - int(count > floor and cost / ((count - 1) * count) == cutoff)
        for cost, count, floor in zip(coefficients, optimum, floors, strict=True)
    ]
    eligible = [cost / (count * (count + 1)) == cutoff for cost, count in zip(coefficients, base, strict=True)]
    to_raise = budget - sum(base)
    if sum(eligible) == to_raise:
        return optimum
    choices = _tie_class_choices(base, eligible, to_raise)
    if choices is None:
        return None
    for i, (count, allowed) in enumerate(zip(base, eligible, strict=True)):
        if allowed and choices[count]:
            choices[count] -= 1
            base[i] += 1
    return base
