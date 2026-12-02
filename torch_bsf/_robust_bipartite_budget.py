"""Minimum vertex-cover witnesses for bipartite robust evaluation profiles."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction
from math import ceil

from torch_bsf._robust_cover import _minimum_bounded_evaluation_counts
from torch_bsf._robust_cut_budget import (
    _left_vertices,
    _minimum_bipartite_edge_target_counts,
    _minimum_threshold_cut_from_arcs,
    _minimum_weighted_bipartite_target_counts,
    _NonBipartiteSupport,
)
from torch_bsf._robust_interval_cover import _one_row_hits
from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable, _SparseProfile


def _alternating_layers(
    roots: Sequence[int], neighbors: Sequence[Sequence[int]], mate: Sequence[int], charge: Callable[[int], None]
) -> tuple[list[int], int | None, set[int]]:
    distance = [-1] * len(neighbors)
    for vertex in roots:
        distance[vertex] = 0
    reached_right: set[int] = set()
    queue = deque(roots)
    terminal = None
    while queue:
        vertex = queue.popleft()
        depth = distance[vertex]
        if terminal is not None and depth > terminal:
            break
        charge(len(neighbors[vertex]))
        for other in neighbors[vertex]:
            if other == mate[vertex]:
                continue
            reached_right.add(other)
            linked = mate[other]
            if linked < 0:
                terminal = depth
            elif terminal is None and distance[linked] < 0:
                distance[linked] = depth + 1
                queue.append(linked)
    return distance, terminal, reached_right


def _augment_layer(
    root: int,
    terminal: int,
    distance: list[int],
    remaining: Sequence[Iterator[int]],
    mate: list[int],
    charge: Callable[[int], None],
) -> None:
    left_path = [root]
    right_path: list[int] = []
    while left_path:
        vertex = left_path[-1]
        depth = distance[vertex]
        for other in remaining[vertex]:
            charge(1)
            linked = mate[other]
            if linked < 0 and depth == terminal:
                right_path.append(other)
                for u, v in zip(left_path, right_path, strict=True):
                    mate[u], mate[v] = v, u
                    distance[u] = -1
                return
            if depth < terminal and linked >= 0 and distance[linked] == depth + 1:
                left_path.append(linked)
                right_path.append(other)
                break
        else:
            distance[vertex] = -1
            left_path.pop()
            if right_path:
                right_path.pop()


def _matching_cover(
    left: Sequence[int], neighbors: Sequence[Sequence[int]], mate: list[int], charge: Callable[[int], None] | None = None
) -> set[int]:
    """Augment vertex-disjoint shortest paths in batches, then extract a cover."""
    spend = charge or (lambda _: None)
    while True:
        spend(len(left) + len(neighbors))
        roots = [vertex for vertex in left if mate[vertex] < 0]
        distance, terminal, reached_right = _alternating_layers(roots, neighbors, mate, spend)
        if terminal is None:
            spend(len(left))
            return {vertex for vertex in left if distance[vertex] < 0} | reached_right
        spend(len(neighbors))
        remaining = [iter(adjacent) for adjacent in neighbors]
        for vertex in roots:
            _augment_layer(vertex, terminal, distance, remaining, mate, spend)


def _minimum_two_row_block_cover(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    floors: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
) -> tuple[int, ...] | None:
    size = len(floors)
    neighbors: list[set[int]] = [set() for _ in range(2 * size)]
    for i, charts in enumerate(links):
        for j, a, b in charts:
            if j <= i:
                continue
            spend(1)
            first, second = a * score(i, floors[i]), b * score(j, floors[j])
            if first + second <= target:
                continue
            if a * score(i, floors[i] + 1) + second <= target or first + b * score(j, floors[j] + 1) <= target:
                return None
            if a * score(i, floors[i] + 2) + second > target or first + b * score(j, floors[j] + 2) > target:
                return None
            neighbors[i].add(size + j)
            neighbors[j].add(size + i)
            neighbors[size + i].add(j)
            neighbors[size + j].add(i)
    cover = _matching_cover(range(size), [sorted(row) for row in neighbors], [-1] * (2 * size), spend)
    return tuple(floor + (i in cover) + (size + i in cover) for i, floor in enumerate(floors))


def _minimum_mixed_row_block_cover(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    floors: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
) -> tuple[int, ...] | None:
    demands: dict[tuple[int, int], int] = {}
    size = len(floors)
    for i, charts in enumerate(links):
        for j, a, b in charts:
            if j <= i:
                continue
            spend(1)
            first, second = a * score(i, floors[i]), b * score(j, floors[j])
            if first + second <= target:
                continue
            after_i, after_j = a * score(i, floors[i] + 1), b * score(j, floors[j] + 1)
            left, right = after_i + second <= target, first + after_j <= target
            if left and right:
                demands.setdefault((i, j), 1)
            elif (
                not left
                and not right
                and after_i + after_j <= target
                and a * score(i, floors[i] + 2) + second <= target
                and first + b * score(j, floors[j] + 2) <= target
            ):
                demands[i, j] = 2
            else:
                return None
    if not demands:
        return tuple(floors)

    spend(4 * size + 6 * len(demands))
    labels = [range(3)] * (2 * size)
    left_indices = set(range(size))
    requirements = (
        (u, increase, size + v, demand - increase)
        for (i, j), demand in demands.items()
        for u, v in ((i, j), (j, i))
        for increase in range(demand)
    )
    doubled = _minimum_threshold_cut_from_arcs(labels, left_indices, requirements, 2 * sum(demands.values()), spend)
    # Averaging the two copies gives a half-integral optimum of the relaxation.
    rounded = [(doubled[i] + doubled[size + i]) // 2 for i in range(size)]
    tight = [(i, j) for (i, j), demand in demands.items() if rounded[i] + rounded[j] < demand]
    if not tight:
        return tuple(floor + increase for floor, increase in zip(floors, rounded, strict=True))

    # A minimum vertex cover resolves the deficits between fractional blocks.
    try:
        cover = _minimum_bipartite_evaluation_counts(size, tight, Fraction(3, 4), charge=spend)
    except _NonBipartiteSupport:
        cover = _minimum_bounded_evaluation_counts(size, tight, charge=spend)
    return tuple(floor + increase + offset - 1 for floor, increase, offset in zip(floors, rounded, cover, strict=True))


def _matched_edge_counts(target: Fraction) -> tuple[int, int]:
    budget = max(2, ceil(2 / target))
    smaller, larger = budget // 2, (budget + 1) // 2
    if Fraction(1, 2 * smaller) + Fraction(1, 2 * larger) > target:
        smaller = larger
    return smaller, larger


def _minimum_bipartite_evaluation_counts(
    size: int, edges: Iterable[tuple[int, int]], target: Fraction, *, charge: Callable[[int], None] | None = None
) -> tuple[int, ...]:
    """Return robust counts from a bipartite cover or perfect matching."""
    adjacent: list[set[int]] = [set() for _ in range(size)]
    for u, v in edges:
        adjacent[u].add(v)
        adjacent[v].add(u)
    neighbors = [sorted(group) for group in adjacent]
    left = _left_vertices(neighbors)
    mate = [-1] * size
    cover = _matching_cover(left, neighbors, mate, charge)
    if target >= Fraction(3, 4):
        return tuple(1 + (vertex in cover) for vertex in range(size))
    left_set = set(left)
    if any(neighbors[v] and mate[v] < 0 for v in range(size)):
        return _minimum_bipartite_edge_target_counts(neighbors, left_set, target, charge=charge)
    smaller, larger = _matched_edge_counts(target)
    counts = [1] * size
    for vertex, neighborhood in enumerate(neighbors):
        if neighborhood:
            counts[vertex] = smaller if vertex in left_set else larger
    return tuple(counts)


def _minimum_edge_profile_robust_counts(
    supports: Sequence[_SparseProfile], floors: Sequence[int], target: Fraction, *, charge: Callable[[int], None] | None = None
) -> tuple[int, ...]:
    """Recognize evaluation profiles that impose vertex cover constraints."""
    if any(len(support) > 2 for support in supports):
        raise _RobustSpecializationUnavailable(
            "With more than two faces, each profile may have positive coefficients on at most two faces."
        )
    if all(len(support) == 2 and _one_row_hits(support, floors, target) for support in supports):
        pairs = [(support[0][0], support[1][0]) for support in supports]
        try:
            offsets = _minimum_bipartite_evaluation_counts(len(floors), pairs, Fraction(3, 4), charge=charge)
        except _NonBipartiteSupport:
            offsets = _minimum_bounded_evaluation_counts(len(floors), pairs, charge=charge)
        return tuple(floor + offset - 1 for floor, offset in zip(floors, offsets, strict=True))
    pair_cost = supports[0][0][1]
    equal_edges = all(floor == 1 for floor in floors) and all(
        len(support) == 2 and all(cost == pair_cost for _, cost in support) for support in supports
    )
    if not equal_edges:
        try:
            return _minimum_weighted_bipartite_target_counts(supports, floors, target, charge=charge)
        except _NonBipartiteSupport as error:
            raise _RobustSpecializationUnavailable("Weighted pair profiles require a bipartite support graph.") from error
    edges = [(support[0][0], support[1][0]) for support in supports]
    effective_target = target / (2 * pair_cost)
    try:
        return _minimum_bipartite_evaluation_counts(len(floors), edges, effective_target, charge=charge)
    except _NonBipartiteSupport as error:
        if effective_target < Fraction(3, 4):
            raise _RobustSpecializationUnavailable("A target below 3/4 requires a bipartite graph.") from error
        return _minimum_bounded_evaluation_counts(len(floors), edges, charge=charge)
