"""Minimum vertex-cover witnesses for bipartite robust evaluation profiles."""

from collections import deque
from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import ceil

from torch_bsf._robust_cover import _minimum_bounded_evaluation_counts
from torch_bsf._robust_cut_budget import _minimum_bipartite_edge_target_counts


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


def _augment_or_cover(left: Sequence[int], neighbors: Sequence[Sequence[int]], mate: list[int]) -> set[int] | None:
    reached_left = {vertex for vertex in left if mate[vertex] < 0}
    parent_right: dict[int, int] = {}
    queue = deque(vertex for vertex in left if mate[vertex] < 0)
    while queue:
        vertex = queue.popleft()
        for other in neighbors[vertex]:
            if other == mate[vertex] or other in parent_right:
                continue
            parent_right[other] = vertex
            if mate[other] < 0:
                while other >= 0:
                    parent = parent_right[other]
                    before = mate[parent]
                    mate[parent] = other
                    mate[other] = parent
                    other = before
                return None
            reached_left.add(mate[other])
            queue.append(mate[other])
    return (set(left) - reached_left) | set(parent_right)


def _matched_edge_counts(target: Fraction) -> tuple[int, int]:
    budget = max(2, ceil(2 / target))
    smaller, larger = budget // 2, (budget + 1) // 2
    if Fraction(1, 2 * smaller) + Fraction(1, 2 * larger) > target:
        smaller = larger
    return smaller, larger


def _minimum_bipartite_evaluation_counts(size: int, edges: Iterable[tuple[int, int]], target: Fraction) -> tuple[int, ...]:
    """Return robust counts from a bipartite cover or perfect matching."""
    adjacent: list[set[int]] = [set() for _ in range(size)]
    for u, v in edges:
        adjacent[u].add(v)
        adjacent[v].add(u)
    neighbors = [sorted(group) for group in adjacent]
    left = _left_vertices(neighbors)
    mate = [-1] * size
    while True:
        cover = _augment_or_cover(left, neighbors, mate)
        if cover is not None:
            break
    if target >= Fraction(3, 4):
        return tuple(1 + (vertex in cover) for vertex in range(size))
    left_set = set(left)
    if any(neighbors[v] and mate[v] < 0 for v in range(size)):
        return _minimum_bipartite_edge_target_counts(neighbors, left_set, target)
    smaller, larger = _matched_edge_counts(target)
    counts = [1] * size
    for vertex, neighborhood in enumerate(neighbors):
        if neighborhood:
            counts[vertex] = smaller if vertex in left_set else larger
    return tuple(counts)


def _minimum_edge_profile_robust_counts(
    costs: Sequence[Sequence[Fraction]], floors: Sequence[int], target: Fraction
) -> tuple[int, ...]:
    """Recognize evaluation profiles that impose vertex cover constraints."""
    message = "Use unit floors and equal two-face profiles for more than two faces."
    if any(floor != 1 for floor in floors):
        raise ValueError(message)
    edges = []
    for profile in costs:
        support = [(i, cost) for i, cost in enumerate(profile) if cost]
        if len(support) != 2 or any(cost != Fraction(1, 2) for _, cost in support):
            raise ValueError(message)
        edges.append((support[0][0], support[1][0]))
    try:
        return _minimum_bipartite_evaluation_counts(len(floors), edges, target)
    except _NonBipartiteSupport as error:
        if target < Fraction(3, 4):
            raise ValueError("A target below 3/4 requires a bipartite graph.") from error
        return _minimum_bounded_evaluation_counts(len(floors), edges)
