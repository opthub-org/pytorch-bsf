"""A minimum-cut reference for robust bipartite edge-profile counts."""

from collections import deque
from collections.abc import Sequence
from fractions import Fraction
from itertools import accumulate
from math import ceil

_CUT_ARC_LIMIT = 1 << 17
_CUT_SEARCH_LIMIT = 1 << 23


class _Cut:
    def __init__(self, nodes: int) -> None:
        self.residual: list[dict[int, int]] = [{} for _ in range(nodes)]
        self.remaining_work = _CUT_SEARCH_LIMIT

    def add(self, first: int, second: int, value: int) -> None:
        if first != second:
            self.residual[first][second] = self.residual[first].get(second, 0) + value
            self.residual[second].setdefault(first, 0)

    def source_side(self) -> set[int]:
        while True:
            parent: dict[int, int] = {0: -1}
            queue = deque([0])
            while queue and 1 not in parent:
                first = queue.popleft()
                self.remaining_work -= len(self.residual[first])
                if self.remaining_work < 0:
                    raise ValueError("The exact robust target cut exceeds the work limit.")
                for second, capacity in self.residual[first].items():
                    if capacity and second not in parent:
                        parent[second] = first
                        queue.append(second)
            if 1 not in parent:
                return set(parent)
            path = []
            vertex = 1
            while vertex:
                first = parent[vertex]
                path.append((first, vertex))
                vertex = first
            amount = min(self.residual[u][v] for u, v in path)
            for u, v in path:
                self.residual[u][v] -= amount
                self.residual[v][u] += amount


def _required_count(count: int, target: Fraction) -> int:
    return ceil(1 / (2 * target - Fraction(1, count)))


def _label_interval(neighbors: Sequence[Sequence[int]], target: Fraction) -> tuple[list[int], list[int]]:
    minimum = 1 + 1 // (2 * target)
    uniform = max(1, ceil(1 / target))
    floors = [minimum if group else 1 for group in neighbors]
    slack = sum(uniform - minimum for group in neighbors if group)
    caps = [
        min(floors[v] + slack, max(floors[v], max(_required_count(floors[u], target) for u in group))) if group else 1
        for v, group in enumerate(neighbors)
    ]
    return floors, caps


def _add_threshold_chains(
    network: _Cut, floors: Sequence[int], caps: Sequence[int], offsets: Sequence[int], left: set[int], barrier: int
) -> None:
    for v, (floor, cap, start) in enumerate(zip(floors, caps, offsets, strict=True)):
        for threshold in range(start, start + cap - floor):
            if v in left:
                network.add(threshold, 1, 1)
                if threshold > start:
                    network.add(threshold, threshold - 1, barrier)
            else:
                network.add(0, threshold, 1)
                if threshold > start:
                    network.add(threshold - 1, threshold, barrier)


def _minimum_bipartite_edge_target_counts(
    neighbors: Sequence[Sequence[int]], left: set[int], target: Fraction
) -> tuple[int, ...]:
    """Return minimum-total feasible unit-floor counts for equal-edge profiles."""
    floors, caps = _label_interval(neighbors, target)
    offsets = list(accumulate((high - low for low, high in zip(floors, caps, strict=True)), initial=2))
    implications = sum((caps[v] - floors[v] + 1) * len(neighbors[v]) for v in left)
    if 2 * (offsets[-1] - 2) + implications > _CUT_ARC_LIMIT:
        raise ValueError("The exact robust target cut exceeds the label limit.")
    network = _Cut(offsets[-1])
    barrier = offsets[-1] - 1
    _add_threshold_chains(network, floors, caps, offsets[:-1], left, barrier)

    for u in sorted(left):
        if not neighbors[u]:
            continue
        for count in range(floors[u], caps[u] + 1):
            required = _required_count(count, target)
            consequence = offsets[u] + count - floors[u] if count < caps[u] else 1
            for v in neighbors[u]:
                if required <= floors[v]:
                    continue
                premise = offsets[v] + required - floors[v] - 1 if required <= caps[v] else 0
                network.add(premise, consequence, barrier)

    side = network.source_side()
    return tuple(
        floor + sum((node in side) == (v in left) for node in range(offsets[v], offsets[v + 1]))
        for v, floor in enumerate(floors)
    )
