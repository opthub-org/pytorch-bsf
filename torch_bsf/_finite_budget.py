"""Compute the least finite budget compatible with a row-count limit."""

from collections import Counter, deque
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import accumulate

_Line = tuple[int, int]
_FLOOR_OPTIMUM_WORK_LIMIT = 1 << 17


def _redundant(first: _Line, middle: _Line, last: _Line) -> bool:
    """Check whether adjacent intersections are in decreasing order."""
    first_slope, first_cost = first
    middle_slope, middle_cost = middle
    last_slope, last_cost = last
    return (middle_cost - first_cost) * (middle_slope - last_slope) >= (last_cost - middle_cost) * (first_slope - middle_slope)


def _value(line: _Line, count: int) -> int:
    slope, cost = line
    return slope * count + cost


class _LowerEnvelope:
    """Minimum of lines with decreasing slopes at nondecreasing queries."""

    def __init__(self) -> None:
        self.lines: deque[_Line] = deque()

    def add(self, slope: int, cost: int) -> None:
        line = (slope, cost)
        while len(self.lines) > 1 and _redundant(self.lines[-2], self.lines[-1], line):
            self.lines.pop()
        self.lines.append(line)

    def minimum(self, count: int) -> int | None:
        while len(self.lines) > 1 and _value(self.lines[1], count) <= _value(self.lines[0], count):
            self.lines.popleft()
        return _value(self.lines[0], count) if self.lines else None


def _minimum_count_budget(floor_counts: Mapping[int, int], max_distinct_counts: int) -> int:
    """Return the minimum budget from a positive floor histogram."""
    size = len(floor_counts)
    if max_distinct_counts >= size:
        return sum(floor * count for floor, count in floor_counts.items())
    if max_distinct_counts == 1:
        return sum(floor_counts.values()) * max(floor_counts)
    floors = sorted(floor_counts)
    sums = list(accumulate((floor_counts[floor] for floor in floors), initial=0))
    previous: list[int | None] = [0] + [None] * size
    for _ in range(max_distinct_counts):
        row: list[int | None] = [None] * (size + 1)
        envelope = _LowerEnvelope()
        for j, floor in enumerate(floors, start=1):
            cost = previous[j - 1]
            if cost is not None:
                envelope.add(-sums[j - 1], cost)
            if (best := envelope.minimum(floor)) is not None:
                row[j] = sums[j] * floor + best
        previous = row
    total = previous[-1]
    assert total is not None
    return total


def _minimum_floor_budget_counts(
    costs: Sequence[Fraction], minima: Sequence[int], budget: int, limit: int
) -> list[int] | None:
    """Optimize risk when no smaller budget can meet the floor and count limits."""
    multiplicities = Counter(minima)
    size = len(multiplicities)
    if limit >= size:
        return list(minima) if budget == sum(minima) else None
    if limit * size**2 > _FLOOR_OPTIMUM_WORK_LIMIT or budget != _minimum_count_budget(multiplicities, limit):
        return None

    floors = sorted(multiplicities)
    totals = dict.fromkeys(floors, Fraction(0))
    for floor, cost in zip(minima, costs, strict=True):
        totals[floor] += cost
    counts = list(accumulate((multiplicities[floor] for floor in floors), initial=0))
    risks = list(accumulate((totals[floor] for floor in floors), initial=Fraction(0)))
    previous = [(0, Fraction(0))] * (size + 1)
    parents = []
    for groups in range(1, limit + 1):
        row = previous.copy()
        splits = [0] * (size + 1)
        for end in range(groups, size + 1):
            count = floors[end - 1]
            first = groups - 1
            starts = (0,) if groups == 1 else range(first, end)
            rows, risk, cut = min(
                (
                    previous[cut][0] + count * (counts[end] - counts[cut]),
                    previous[cut][1] + (risks[end] - risks[cut]) / count,
                    cut,
                )
                for cut in starts
            )
            row[end], splits[end] = (rows, risk), cut
        previous = row
        parents.append(splits)
    levels = {}
    end = size
    for splits in reversed(parents):
        cut = splits[end]
        levels.update(dict.fromkeys(floors[cut:end], floors[end - 1]))
        end = cut
    return [levels[floor] for floor in minima]


def _guaranteed_count_budget(floor_counts: Mapping[int, int], max_distinct_counts: int) -> int | None:
    """Find the least total that lets a designated face take all further rows."""
    floors = sorted(floor_counts)
    size = len(floors)
    multiplicities = [floor_counts[floor] for floor in floors]
    if sum(multiplicities) == 1 or max_distinct_counts > size:
        return sum(floor * count for floor, count in floor_counts.items())
    if max_distinct_counts == 1:
        return None
    sums = list(accumulate(multiplicities, initial=0))
    ordinary_before: list[int | None] = [0] + [None] * size
    reserved_before: list[int | None] = [None] * (size + 1)
    if multiplicities[0] == 1:
        reserved_before[1] = floors[0]

    for _ in range(max_distinct_counts - 1):
        ordinary_before, reserved_before = _reserved_budget_layer(
            floors, multiplicities, sums, ordinary_before, reserved_before
        )
    result = reserved_before[-1]
    assert result is not None
    return result


def _reserved_budget_layer(
    floors: list[int],
    multiplicities: list[int],
    sums: list[int],
    ordinary_before: list[int | None],
    reserved_before: list[int | None],
) -> tuple[list[int | None], list[int | None]]:
    """Extend prefix costs by one interval with or without a reserved face."""
    ordinary: list[int | None] = [None] * (len(floors) + 1)
    reserved: list[int | None] = [None] * (len(floors) + 1)
    ordinary_starts = _LowerEnvelope()
    reserved_starts = _LowerEnvelope()
    reserved_inside = _LowerEnvelope()
    for t, floor in enumerate(floors, start=1):
        prefix_size = sums[t]
        if (cost := ordinary_before[t - 1]) is not None:
            ordinary_starts.add(-sums[t - 1], cost)
        if (cost := reserved_before[t - 1]) is not None:
            reserved_starts.add(-sums[t - 1], cost)
        if t >= 2 and (cost := ordinary_before[t - 2]) is not None:
            reserved_inside.add(-sums[t - 2], cost + floors[t - 2])

        if (cost := ordinary_starts.minimum(floor)) is not None:
            ordinary[t] = prefix_size * floor + cost
        choices = []
        # A singleton final class can contain only the reserved face.
        multiplicity = multiplicities[t - 1]
        last_prefix = ordinary if multiplicity == 1 else ordinary_before
        if (cost := last_prefix[t - 1]) is not None:
            choices.append(cost + multiplicity * floor)
        if (cost := reserved_starts.minimum(floor)) is not None:
            choices.append(prefix_size * floor + cost)
        if (cost := reserved_inside.minimum(floor)) is not None:
            choices.append((prefix_size - 1) * floor + cost)
        reserved[t] = min(choices, default=None)
    return ordinary, reserved
