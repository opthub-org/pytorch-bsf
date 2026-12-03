"""Bounded exact vertex covers for robust edge-profile budgets."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable

_Edge = tuple[int, int]
_COVER_WORK_LIMIT = 1 << 20


@dataclass(slots=True)
class _CoverWork:
    remaining: int
    charge: Callable[[int], None] | None = None

    def spend(self, edges: int) -> None:
        self.remaining -= edges
        if self.remaining < 0:
            raise _RobustSpecializationUnavailable("The exact robust target cover search exceeds the work limit.")
        if self.charge is not None:
            self.charge(edges)


def _without(edges: Sequence[_Edge], vertices: set[int]) -> tuple[_Edge, ...]:
    return tuple((u, v) for u, v in edges if u not in vertices and v not in vertices)


def _maximal_matching_vertices(edges: Sequence[_Edge]) -> set[int]:
    covered: set[int] = set()
    for u, v in edges:
        if u not in covered and v not in covered:
            covered.update((u, v))
    return covered


def _adjacency(edges: Iterable[_Edge]) -> dict[int, set[int]]:
    neighbors: dict[int, set[int]] = {}
    for u, v in edges:
        neighbors.setdefault(u, set()).add(v)
        neighbors.setdefault(v, set()).add(u)
    return neighbors


def _edge_components(edges: Sequence[_Edge], *, order_edges: bool = True) -> Iterator[tuple[_Edge, ...]]:
    yield from _adjacency_edge_components(_adjacency(edges), order_edges=order_edges)


def _adjacency_edge_components(neighbors: dict[int, set[int]], *, order_edges: bool) -> Iterator[tuple[_Edge, ...]]:
    unseen = set(neighbors)
    for seed in neighbors:
        if seed not in unseen:
            continue
        unseen.remove(seed)
        pending = [seed]
        connected = []
        while pending:
            v = pending.pop()
            for other in neighbors[v]:
                if v < other:
                    connected.append((v, other))
                if other in unseen:
                    unseen.remove(other)
                    pending.append(other)
        yield tuple(sorted(connected) if order_edges else connected)


def _bounded_cover(edges: tuple[_Edge, ...], budget: int, work: _CoverWork) -> set[int] | None:
    stack: list[tuple[tuple[_Edge, ...], set[int]]] = [(edges, set())]
    while stack:
        remaining, selected = stack.pop()
        while remaining:
            work.spend(len(remaining))
            available = budget - len(selected)
            if available <= 0:
                break
            neighbors = _adjacency(remaining)
            vertex = max(neighbors, key=lambda item: (len(neighbors[item]), -item))
            forced = len(neighbors[vertex]) > available
            if not forced:
                leaf = next((adjacent for adjacent in neighbors.values() if len(adjacent) == 1), None)
                if leaf is not None:
                    vertex = next(iter(leaf))
                    forced = True
            if forced:
                selected.add(vertex)
                remaining = _without(remaining, {vertex})
                continue
            matching = _maximal_matching_vertices(remaining)
            if len(matching) // 2 > available:
                break
            need = neighbors[vertex]
            if len(need) <= available:
                stack.append((_without(remaining, need), selected | need))
            selected.add(vertex)
            remaining = _without(remaining, {vertex})
        if not remaining:
            return selected
    return None


def _minimum_bounded_evaluation_counts(
    size: int, edges: Iterable[_Edge], *, charge: Callable[[int], None] | None = None
) -> tuple[int, ...]:
    """Solve the robust equal-edge evaluation problem on an arbitrary small graph."""
    graph = tuple(sorted({(min(u, v), max(u, v)) for u, v in edges}))
    work = _CoverWork(_COVER_WORK_LIMIT, charge)
    selected: set[int] = set()
    for component in _edge_components(graph):
        selected.update(_minimum_cover(component, work))
    return tuple(1 + (vertex in selected) for vertex in range(size))


def _minimum_connected_evaluation_counts(
    size: int, component: Sequence[_Edge], *, charge: Callable[[int], None]
) -> tuple[int, ...]:
    # The caller already extracted the sole connected component as unique,
    # low-to-high edges. Match the generic solver's sorted order and meter.
    selected = _minimum_cover(tuple(sorted(component)), _CoverWork(_COVER_WORK_LIMIT, charge))
    return tuple(1 + (vertex in selected) for vertex in range(size))


def _minimum_cover(graph: tuple[_Edge, ...], work: _CoverWork) -> set[int]:
    best = _maximal_matching_vertices(graph)
    lower, upper = len(best) // 2, len(best)
    while lower < upper:
        middle = (lower + upper) // 2
        candidate = _bounded_cover(graph, middle, work)
        if candidate is None:
            lower = middle + 1
        else:
            best = candidate
            upper = len(candidate)
    return best
