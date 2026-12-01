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


_Link = tuple[int, Fraction, Fraction]


def _required_count(count: int, first: Fraction, second: Fraction, target: Fraction) -> int:
    return ceil(second / (target - first / count))


def _label_interval(
    profiles: Sequence[Sequence[_Link]], minima: Sequence[int], target: Fraction
) -> tuple[list[int], list[int]]:
    floors = [
        max(minimum, max((1 + first // target for _, first, _ in links), default=1))
        for minimum, links in zip(minima, profiles, strict=True)
    ]
    uniform = [
        max(floor, max((ceil((first + second) / target) for _, first, second in links), default=1))
        for floor, links in zip(floors, profiles, strict=True)
    ]
    slack = sum(uniform) - sum(floors)
    caps = [
        min(
            floor + slack,
            max(floor, max((_required_count(floors[u], second, first, target) for u, first, second in links), default=1)),
        )
        for floor, links in zip(floors, profiles, strict=True)
    ]
    return floors, caps


class _NonBipartiteSupport(ValueError):
    """The evaluation profiles contain an odd cycle."""


def _left_vertices(neighbors: Sequence[Sequence[int]]) -> list[int]:
    sides = [0] * len(neighbors)
    for seed in range(len(neighbors)):
        if sides[seed]:
            continue
        sides[seed] = 1
        queue = deque([seed])
        while queue:
            vertex = queue.popleft()
            for other in neighbors[vertex]:
                if sides[other] == sides[vertex]:
                    raise _NonBipartiteSupport
                if not sides[other]:
                    sides[other] = -sides[vertex]
                    queue.append(other)
    return [vertex for vertex, side in enumerate(sides) if side == 1]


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
    half = Fraction(1, 2)
    profiles = [[(u, half, half) for u in group] for group in neighbors]
    return _minimum_weighted_cut_counts(profiles, [1] * len(neighbors), target, left)


def _minimum_weighted_cut_counts(
    profiles: Sequence[Sequence[_Link]], minima: Sequence[int], target: Fraction, left: set[int]
) -> tuple[int, ...]:
    floors, caps = _label_interval(profiles, minima, target)
    offsets = list(accumulate((high - low for low, high in zip(floors, caps, strict=True)), initial=2))
    implications = sum((caps[v] - floors[v] + 1) * len(profiles[v]) for v in left)
    if 2 * (offsets[-1] - 2) + implications > _CUT_ARC_LIMIT:
        raise ValueError("The exact robust target cut exceeds the label limit.")
    network = _Cut(offsets[-1])
    barrier = offsets[-1] - 1
    _add_threshold_chains(network, floors, caps, offsets[:-1], left, barrier)

    for u in sorted(left):
        for v, first, second in profiles[u]:
            for count in range(floors[u], caps[u] + 1):
                required = _required_count(count, first, second, target)
                if required <= floors[v]:
                    continue
                consequence = offsets[u] + count - floors[u] if count < caps[u] else 1
                premise = offsets[v] + required - floors[v] - 1 if required <= caps[v] else 0
                network.add(premise, consequence, barrier)
    side = network.source_side()
    return tuple(
        floor + sum((node in side) == (v in left) for node in range(offsets[v], offsets[v + 1]))
        for v, floor in enumerate(floors)
    )


def _minimum_weighted_bipartite_target_counts(
    supports: Sequence[list[tuple[int, Fraction]]], floors: Sequence[int], target: Fraction
) -> tuple[int, ...]:
    """Return exact minimum-total counts for weighted profiles on at most two faces."""
    profiles: list[list[_Link]] = [[] for _ in floors]
    minima = list(floors)
    for support in supports:
        if len(support) == 1:
            vertex, cost = support[0]
            minima[vertex] = max(minima[vertex], ceil(cost / target))
        elif len(support) == 2:
            (u, first), (v, second) = support
            profiles[u].append((v, first, second))
            profiles[v].append((u, second, first))
    neighbors = [[other for other, _, _ in links] for links in profiles]
    left = set(_left_vertices(neighbors))
    return _minimum_weighted_cut_counts(profiles, minima, target, left)
