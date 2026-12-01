"""Compute the least finite budget compatible with a row-count limit."""

from collections import deque
from collections.abc import Mapping
from itertools import accumulate

_Line = tuple[int, int]


def _redundant(first: _Line, middle: _Line, last: _Line) -> bool:
    """Check whether adjacent intersections are in decreasing order."""
    first_slope, first_cost = first
    middle_slope, middle_cost = middle
    last_slope, last_cost = last
    return (middle_cost - first_cost) * (middle_slope - last_slope) >= (last_cost - middle_cost) * (first_slope - middle_slope)


def _value(line: _Line, count: int) -> int:
    slope, cost = line
    return slope * count + cost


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
        envelope: deque[_Line] = deque()
        for j, floor in enumerate(floors, start=1):
            cost = previous[j - 1]
            if cost is not None:
                line = (-sums[j - 1], cost)
                while len(envelope) > 1 and _redundant(envelope[-2], envelope[-1], line):
                    envelope.pop()
                envelope.append(line)
            while len(envelope) > 1 and _value(envelope[1], floor) <= _value(envelope[0], floor):
                envelope.popleft()
            if envelope:
                row[j] = sums[j] * floor + _value(envelope[0], floor)
        previous = row
    total = previous[-1]
    assert total is not None
    return total
